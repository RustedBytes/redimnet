//! The building blocks of ReDimNet2, inference only.
//!
//! Each `load` function reads the parameters of the PyTorch module at `prefix` and returns the
//! equivalent Burn module; BatchNorms that follow a linear operation are folded into it.

use burn::module::{Module, Param};
use burn::nn::conv::{Conv1d, Conv2d};
use burn::nn::{GroupNorm, LayerNorm, LayerNormConfig, Linear};
use burn::tensor::activation::{gelu, gelu_approximate, relu, softmax};
use burn::tensor::{Device, Tensor};

use crate::Result;
use crate::config::{AttOptions, Block1dKind};
use crate::weights::{BnAffine, Raw, Weights, conv1d, conv2d, fold_affine, linear};

/// LayerNorm over the channel dimension (dim 1) of `[B, C, ...]`, `data_format="channels_first"`.
#[derive(Module, Debug)]
pub(crate) struct ChannelNorm {
    weight: Param<Tensor<1>>,
    bias: Param<Tensor<1>>,
    eps: f64,
}

impl ChannelNorm {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        c: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            weight: w.get(&format!("{prefix}.weight"), &[c])?.param1(device),
            bias: w.get(&format!("{prefix}.bias"), &[c])?.param1(device),
            eps,
        })
    }

    pub(crate) fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let mean = x.clone().mean_dim(1);
        let x = x - mean;
        let var = x.clone().square().mean_dim(1);
        let x = x / (var + self.eps).sqrt();
        x * channel_view::<D>(self.weight.val()) + channel_view::<D>(self.bias.val())
    }
}

/// `[C]` viewed as `[1, C, 1, ...]` for broadcasting over `[B, C, ...]`.
fn channel_view<const D: usize>(t: Tensor<1>) -> Tensor<D> {
    let [c] = t.dims();
    let mut shape = [1usize; D];
    shape[1] = c;
    t.reshape(shape)
}

/// A per-channel affine `x * scale + shift`: an inference-time BatchNorm that could not be
/// folded into a neighbouring layer.
#[derive(Module, Debug)]
pub(crate) struct Affine {
    scale: Param<Tensor<1>>,
    shift: Param<Tensor<1>>,
}

impl Affine {
    pub(crate) fn new(bn: &BnAffine, device: &Device) -> Self {
        let c = bn.scale.len();
        Self {
            scale: Raw::new(vec![c], bn.scale.clone()).param1(device),
            shift: Raw::new(vec![c], bn.shift.clone()).param1(device),
        }
    }

    pub(crate) fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        x * channel_view::<D>(self.scale.val()) + channel_view::<D>(self.shift.val())
    }
}

/// A GroupNorm (`nn.GroupNorm`, eps 1e-5) from the checkpoint.
pub(crate) fn group_norm(
    w: &mut Weights,
    prefix: &str,
    groups: usize,
    channels: usize,
    device: &Device,
) -> Result<GroupNorm> {
    Ok(GroupNorm {
        gamma: Some(
            w.get(&format!("{prefix}.weight"), &[channels])?
                .param1(device),
        ),
        beta: Some(
            w.get(&format!("{prefix}.bias"), &[channels])?
                .param1(device),
        ),
        num_groups: groups,
        num_channels: channels,
        epsilon: 1e-5,
        affine: true,
    })
}

fn layer_norm(
    w: &mut Weights,
    prefix: &str,
    c: usize,
    eps: f64,
    device: &Device,
) -> Result<LayerNorm> {
    let mut ln = LayerNormConfig::new(c).with_epsilon(eps).init(device);
    ln.gamma = w.get(&format!("{prefix}.weight"), &[c])?.param1(device);
    ln.beta = Some(w.get(&format!("{prefix}.bias"), &[c])?.param1(device));
    Ok(ln)
}

fn load_linear(
    w: &mut Weights,
    prefix: &str,
    i: usize,
    o: usize,
    device: &Device,
) -> Result<Linear> {
    let weight = w.get(&format!("{prefix}.weight"), &[o, i])?;
    let bias = w.get(&format!("{prefix}.bias"), &[o])?;
    Ok(linear(&weight, Some(&bias.data), device))
}

/// A 1x1 / pointwise `Conv1d` with bias.
fn load_pw1d(w: &mut Weights, prefix: &str, i: usize, o: usize, device: &Device) -> Result<Conv1d> {
    let weight = w.get(&format!("{prefix}.weight"), &[o, i, 1])?;
    let bias = w.get(&format!("{prefix}.bias"), &[o])?;
    Ok(conv1d(&weight, Some(&bias.data), 1, 1, device))
}

// ---------------------------------------------------------------------------------------
// 2D blocks
// ---------------------------------------------------------------------------------------

/// `ResBasicBlock` with `Gdiv=1` and no frequency-wise SE: depthwise 3x3 + pointwise, twice.
#[derive(Module, Debug)]
pub(crate) struct ResBasicBlock {
    conv1: Conv2d,
    conv1pw: Conv2d,
    bn1: Affine,
    conv2: Conv2d,
    /// `conv2pw` with `bn2` folded in.
    conv2pw: Conv2d,
}

impl ResBasicBlock {
    /// `prefix` names the `ConvBlock2d`; the block itself is its `conv_block`.
    pub(crate) fn load(w: &mut Weights, prefix: &str, c: usize, device: &Device) -> Result<Self> {
        let prefix = &format!("{prefix}.conv_block");
        let conv1 = w.get(&format!("{prefix}.conv1.weight"), &[c, 1, 3, 3])?;
        let pw1 = w.get(&format!("{prefix}.conv1pw.weight"), &[c, c, 1, 1])?;
        let pw1b = w.get(&format!("{prefix}.conv1pw.bias"), &[c])?;
        let bn1 = w.batch_norm(&format!("{prefix}.bn1"), c, 1e-5)?;
        let conv2 = w.get(&format!("{prefix}.conv2.weight"), &[c, 1, 3, 3])?;
        let mut pw2 = w.get(&format!("{prefix}.conv2pw.weight"), &[c, c, 1, 1])?;
        let mut pw2b = w.get(&format!("{prefix}.conv2pw.bias"), &[c])?.data;
        let bn2 = w.batch_norm(&format!("{prefix}.bn2"), c, 1e-5)?;
        fold_affine(&mut pw2, &mut pw2b, &bn2);
        Ok(Self {
            conv1: conv2d(&conv1, None, [1, 1], [1, 1], c, device),
            conv1pw: conv2d(&pw1, Some(&pw1b.data), [1, 1], [0, 0], 1, device),
            bn1: Affine::new(&bn1, device),
            conv2: conv2d(&conv2, None, [1, 1], [1, 1], c, device),
            conv2pw: conv2d(&pw2, Some(&pw2b), [1, 1], [0, 0], 1, device),
        })
    }

    pub(crate) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let out = self.conv1pw.forward(self.conv1.forward(x.clone()));
        let out = self.bn1.forward(relu(out));
        let out = self.conv2pw.forward(self.conv2.forward(out));
        relu(out + x)
    }
}

// ---------------------------------------------------------------------------------------
// 1D blocks
// ---------------------------------------------------------------------------------------

/// `ConvNeXtLikeBlock` (dim=1, BatchNorm in the middle, GELU): depthwise convolutions with
/// the BatchNorm folded in, GELU, pointwise convolution, residual.
#[derive(Module, Debug)]
pub(crate) struct ConvNeXt1d {
    dwconvs: Vec<Conv1d>,
    pwconv: Conv1d,
}

impl ConvNeXt1d {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        c: usize,
        kernels: &[usize],
        device: &Device,
    ) -> Result<Self> {
        let n = kernels.len();
        let bn = w.batch_norm(&format!("{prefix}.norm"), c * n, 1e-5)?;
        let mut dwconvs = Vec::with_capacity(n);
        for (j, &k) in kernels.iter().enumerate() {
            let mut weight = w.get(&format!("{prefix}.dwconvs.{j}.weight"), &[c, 1, k])?;
            let mut bias = w.get(&format!("{prefix}.dwconvs.{j}.bias"), &[c])?.data;
            let slice = BnAffine {
                scale: bn.scale[j * c..(j + 1) * c].to_vec(),
                shift: bn.shift[j * c..(j + 1) * c].to_vec(),
            };
            fold_affine(&mut weight, &mut bias, &slice);
            dwconvs.push(conv1d(&weight, Some(&bias), c, 1, device));
        }
        Ok(Self {
            dwconvs,
            pwconv: load_pw1d(w, &format!("{prefix}.pwconv1"), c * n, c, device)?,
        })
    }

    pub(crate) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = if self.dwconvs.len() == 1 {
            self.dwconvs[0].forward(x.clone())
        } else {
            Tensor::cat(
                self.dwconvs.iter().map(|c| c.forward(x.clone())).collect(),
                1,
            )
        };
        x + self.pwconv.forward(gelu(h))
    }
}

/// Feed-forward activation of the transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Act {
    GeluTanh,
    Gelu,
    Relu,
}

impl Act {
    fn from_name(name: Option<&str>) -> Self {
        match name.unwrap_or("gelu_new") {
            "gelu" => Self::Gelu,
            "relu" => Self::Relu,
            _ => Self::GeluTanh,
        }
    }

    fn apply<const D: usize>(self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Self::GeluTanh => gelu_approximate(x),
            Self::Gelu => gelu(x),
            Self::Relu => relu(x),
        }
    }
}

/// `TransformerEncoderLayer` (post-norm) on `[B, C, T]`.
#[derive(Module, Debug)]
pub(crate) struct TransformerLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    layer_norm: LayerNorm,
    ff_in: Linear,
    ff_out: Linear,
    final_layer_norm: LayerNorm,
    n_head: usize,
    #[module(skip)]
    act: Act,
}

impl TransformerLayer {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        c: usize,
        mlp: usize,
        n_head: usize,
        opts: &AttOptions,
        device: &Device,
    ) -> Result<Self> {
        let eps = opts.ln_eps.unwrap_or(1e-6);
        let a = format!("{prefix}.attention");
        Ok(Self {
            q_proj: load_linear(w, &format!("{a}.q_proj"), c, c, device)?,
            k_proj: load_linear(w, &format!("{a}.k_proj"), c, c, device)?,
            v_proj: load_linear(w, &format!("{a}.v_proj"), c, c, device)?,
            out_proj: load_linear(w, &format!("{a}.out_proj"), c, c, device)?,
            layer_norm: layer_norm(w, &format!("{prefix}.layer_norm"), c, eps, device)?,
            ff_in: load_linear(
                w,
                &format!("{prefix}.feed_forward.intermediate_dense"),
                c,
                mlp,
                device,
            )?,
            ff_out: load_linear(
                w,
                &format!("{prefix}.feed_forward.output_dense"),
                mlp,
                c,
                device,
            )?,
            final_layer_norm: layer_norm(w, &format!("{prefix}.final_layer_norm"), c, eps, device)?,
            n_head,
            act: Act::from_name(opts.act.as_deref()),
        })
    }

    /// `x`: `[B, C, T]`.
    pub(crate) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let x = x.swap_dims(1, 2); // [B, T, C]
        let [b, t, c] = x.dims();
        let (h, hd) = (self.n_head, c / self.n_head);
        let heads = |y: Tensor<3>| y.reshape([b, t, h, hd]).swap_dims(1, 2); // [B, H, T, hd]
        let q = heads(self.q_proj.forward(x.clone())) * (hd as f64).powf(-0.5);
        let k = heads(self.k_proj.forward(x.clone()));
        let v = heads(self.v_proj.forward(x.clone()));
        let att = softmax(q.matmul(k.swap_dims(2, 3)), 3);
        let o = att.matmul(v).swap_dims(1, 2).reshape([b, t, c]);
        let x = self.layer_norm.forward(x + self.out_proj.forward(o));
        let ff = self
            .ff_out
            .forward(self.act.apply(self.ff_in.forward(x.clone())));
        self.final_layer_norm.forward(x + ff).swap_dims(1, 2)
    }
}

/// `PosEncConv`: `x + LayerNorm(depthwise_conv(x))`.
#[derive(Module, Debug)]
pub(crate) struct PosEncConv {
    conv: Conv1d,
    norm: ChannelNorm,
}

impl PosEncConv {
    fn load(w: &mut Weights, prefix: &str, c: usize, k: usize, device: &Device) -> Result<Self> {
        let weight = w.get(&format!("{prefix}.conv.weight"), &[c, 1, k])?;
        let bias = w.get(&format!("{prefix}.conv.bias"), &[c])?;
        Ok(Self {
            conv: conv1d(&weight, Some(&bias.data), c, 1, device),
            norm: ChannelNorm::load(w, &format!("{prefix}.norm"), c, 1e-6, device)?,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x.clone() + self.norm.forward(self.conv.forward(x))
    }
}

/// Pointwise MLP of the `fc` 1D block.
#[derive(Module, Debug)]
pub(crate) struct Fc1d {
    up: Conv1d,
    norm: ChannelNorm,
    down: Conv1d,
}

/// The internal block of `TimeContextBlock1d`.
#[derive(Module, Debug)]
pub(crate) struct Tcm {
    pos: Option<PosEncConv>,
    convs: Vec<ConvNeXt1d>,
    att: Option<TransformerLayer>,
    fc: Option<Fc1d>,
}

impl Tcm {
    fn load(
        w: &mut Weights,
        prefix: &str,
        hc: usize,
        kind: Block1dKind,
        opts: &AttOptions,
        device: &Device,
    ) -> Result<Self> {
        let mut tcm = Self {
            pos: None,
            convs: Vec::new(),
            att: None,
            fc: None,
        };
        match kind {
            Block1dKind::ConvAtt => {
                for (i, k) in [7, 19, 31, 59].into_iter().enumerate() {
                    tcm.convs.push(ConvNeXt1d::load(
                        w,
                        &format!("{prefix}.{i}"),
                        hc,
                        &[k],
                        device,
                    )?);
                }
                tcm.att = Some(TransformerLayer::load(
                    w,
                    &format!("{prefix}.4"),
                    hc,
                    hc,
                    4,
                    opts,
                    device,
                )?);
            }
            Block1dKind::Att => {
                tcm.pos = Some(PosEncConv::load(w, &format!("{prefix}.0"), hc, 59, device)?);
                tcm.att = Some(TransformerLayer::load(
                    w,
                    &format!("{prefix}.1"),
                    hc,
                    hc * 2,
                    4,
                    opts,
                    device,
                )?);
            }
            Block1dKind::Conv => {
                for i in 0..4 {
                    tcm.convs.push(ConvNeXt1d::load(
                        w,
                        &format!("{prefix}.{i}"),
                        hc,
                        &[7, 15, 31],
                        device,
                    )?);
                }
            }
            Block1dKind::Fc => {
                tcm.fc = Some(Fc1d {
                    up: load_pw1d(w, &format!("{prefix}.0"), hc, hc * 2, device)?,
                    norm: ChannelNorm::load(w, &format!("{prefix}.1"), hc * 2, 1e-6, device)?,
                    down: load_pw1d(w, &format!("{prefix}.3"), hc * 2, hc, device)?,
                });
            }
        }
        Ok(tcm)
    }

    fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        if let Some(pos) = &self.pos {
            x = pos.forward(x);
        }
        for conv in &self.convs {
            x = conv.forward(x);
        }
        if let Some(att) = &self.att {
            x = att.forward(x);
        }
        if let Some(fc) = &self.fc {
            x = fc.down.forward(gelu(fc.norm.forward(fc.up.forward(x))));
        }
        x
    }
}

/// `TimeContextBlock1d`: reduce channels, time-context block, expand, residual.
#[derive(Module, Debug)]
pub(crate) struct TimeContextBlock1d {
    red_dim_conv: Conv1d,
    red_dim_norm: ChannelNorm,
    tcm: Tcm,
    exp_dim_conv: Conv1d,
}

impl TimeContextBlock1d {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        c: usize,
        hc: usize,
        kind: Block1dKind,
        opts: &AttOptions,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            red_dim_conv: load_pw1d(w, &format!("{prefix}.red_dim_conv.0"), c, hc, device)?,
            red_dim_norm: ChannelNorm::load(
                w,
                &format!("{prefix}.red_dim_conv.1"),
                hc,
                1e-6,
                device,
            )?,
            tcm: Tcm::load(w, &format!("{prefix}.tcm"), hc, kind, opts, device)?,
            exp_dim_conv: load_pw1d(w, &format!("{prefix}.exp_dim_conv"), hc, c, device)?,
        })
    }

    pub(crate) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self
            .red_dim_norm
            .forward(self.red_dim_conv.forward(x.clone()));
        x + self.exp_dim_conv.forward(self.tcm.forward(h))
    }
}

// ---------------------------------------------------------------------------------------
// Structural helpers
// ---------------------------------------------------------------------------------------

/// `to1d`: `[B, C, F, T]` -> `[B, F*C, T]` (frequency-major).
pub(crate) fn to1d(x: Tensor<4>) -> Tensor<3> {
    let [b, c, f, t] = x.dims();
    x.swap_dims(1, 2).reshape([b, f * c, t])
}

/// `to2d`: `[B, F*C, T]` -> `[B, C, F, T]`.
pub(crate) fn to2d(x: Tensor<3>, f: usize, c: usize) -> Tensor<4> {
    let [b, _, t] = x.dims();
    x.reshape([b, f, c, t]).swap_dims(1, 2)
}

/// Nearest-neighbour upsampling along time by an integer factor.
pub(crate) fn upsample_time(x: Tensor<3>, factor: usize) -> Tensor<3> {
    if factor == 1 {
        return x;
    }
    let [b, c, t] = x.dims();
    x.unsqueeze_dim::<4>(3)
        .expand([b, c, t, factor])
        .reshape([b, c, t * factor])
}

/// `weigth1d`: softmax-weighted sum of feature maps. The softmax is taken at load time.
#[derive(Module, Debug)]
pub(crate) struct Weight1d {
    /// `[N, C, 1]`, softmaxed over `N`.
    weights: Param<Tensor<3>>,
}

impl Weight1d {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        n: usize,
        cw: usize,
        device: &Device,
    ) -> Result<Self> {
        let raw = w.get(&format!("{prefix}.w"), &[1, n, cw, 1])?;
        let mut soft = raw.data.clone();
        for j in 0..cw {
            let max = (0..n)
                .map(|i| raw.data[i * cw + j])
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = (0..n)
                .map(|i| ((raw.data[i * cw + j] - max) as f64).exp())
                .sum();
            for i in 0..n {
                soft[i * cw + j] = (((raw.data[i * cw + j] - max) as f64).exp() / sum) as f32;
            }
        }
        Ok(Self {
            weights: Raw::new(vec![n, cw, 1], soft).param([n, cw, 1], device),
        })
    }

    pub(crate) fn forward(&self, xs: &[Tensor<3>]) -> Tensor<3> {
        let w = self.weights.val();
        let [n, c, _] = w.dims();
        assert_eq!(n, xs.len(), "weigth1d expects {n} feature maps");
        let mut acc: Option<Tensor<3>> = None;
        for (i, x) in xs.iter().enumerate() {
            let wi = w.clone().narrow(0, i, 1).reshape([1, c, 1]);
            let term = x.clone() * wi;
            acc = Some(match acc {
                Some(a) => a + term,
                None => term,
            });
        }
        acc.expect("at least one feature map")
    }
}

/// `[B, D, T]` -> the attentive statistics `[B, 2D]` of `ASTP` with global context.
#[derive(Module, Debug)]
pub(crate) struct Astp {
    /// The part of `linear1` that multiplies `x`, `[bottleneck, D, 1]`.
    lin_x: Conv1d,
    /// The parts multiplying the global mean and std, `[bottleneck, D]` each (None without
    /// global context).
    lin_mean: Option<Param<Tensor<2>>>,
    lin_std: Option<Param<Tensor<2>>>,
    linear2: Conv1d,
}

impl Astp {
    pub(crate) fn load(
        w: &mut Weights,
        prefix: &str,
        d: usize,
        global: bool,
        device: &Device,
    ) -> Result<Self> {
        let bott = 128;
        let din = if global { 3 * d } else { d };
        let w1 = w.get(&format!("{prefix}.linear1.weight"), &[bott, din, 1])?;
        let b1 = w.get(&format!("{prefix}.linear1.bias"), &[bott])?;
        let part = |k: usize| {
            let mut out = Vec::with_capacity(bott * d);
            for o in 0..bott {
                out.extend_from_slice(&w1.data[o * din + k * d..o * din + (k + 1) * d]);
            }
            Raw::new(vec![bott, d, 1], out)
        };
        let (lin_mean, lin_std) = if global {
            // Stored transposed, `[D, bottleneck]`, for `stats [B, D] @ W`.
            let tr = |r: Raw| {
                let mut t = vec![0f32; bott * d];
                for o in 0..bott {
                    for i in 0..d {
                        t[i * bott + o] = r.data[o * d + i];
                    }
                }
                Raw::new(vec![d, bott], t).param([d, bott], device)
            };
            (Some(tr(part(1))), Some(tr(part(2))))
        } else {
            (None, None)
        };
        Ok(Self {
            lin_x: conv1d(&part(0), Some(&b1.data), 1, 1, device),
            lin_mean,
            lin_std,
            linear2: load_pw1d(w, &format!("{prefix}.linear2"), bott, d, device)?,
        })
    }

    pub(crate) fn forward(&self, x: Tensor<3>) -> Tensor<2> {
        let [b, d, _] = x.dims();
        let mut h = self.lin_x.forward(x.clone()); // [B, bott, T]
        if let (Some(wm), Some(ws)) = (&self.lin_mean, &self.lin_std) {
            let mean = x.clone().mean_dim(2).reshape([b, d]);
            // torch.var is unbiased by default.
            let std = (x.clone().var(2).reshape([b, d]) + 1e-7).sqrt();
            let ctx = mean.matmul(wm.val()) + std.matmul(ws.val()); // [B, bott]
            let [_, bott] = ctx.dims();
            h = h + ctx.reshape([b, bott, 1]);
        }
        let alpha = softmax(self.linear2.forward(h.tanh()), 2);
        let mean = (alpha.clone() * x.clone()).sum_dim(2); // [B, D, 1]
        let var = (alpha * x.square()).sum_dim(2) - mean.clone().square();
        let std = var.clamp_min(1e-7).sqrt();
        Tensor::cat(vec![mean, std], 1).reshape([b, 2 * d])
    }
}
