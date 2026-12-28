//! ReDimNet2: the backbone (`ReDimNet2`) and the embedding model (`ReDimNet2Wrap`).

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv2d};
use burn::nn::{GroupNorm, Linear};
use burn::tensor::{Device, Tensor, TensorData};

use crate::config::ModelConfig;
use crate::features::TfMelBanks;
use crate::layers::{
    Affine, Astp, ChannelNorm, ResBasicBlock, TimeContextBlock1d, Weight1d, group_norm, to1d, to2d,
    upsample_time,
};
use crate::weights::{Raw, Weights, conv1d, conv2d, fold_affine, linear};
use crate::{Error, Result};

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// One stage: aggregate, back to 2D, strided convolution, 2D blocks, optional channel
/// projection, back to 1D, optional 1D block, upsampling to full time resolution.
#[derive(Module, Debug)]
struct Stage {
    agg: Weight1d,
    tconv: Conv2d,
    blocks: Vec<ResBasicBlock>,
    /// 1x1 projection back to `c` channels with its BatchNorm folded in (`conv_exp != 1`).
    proj: Option<Conv2d>,
    block1d: Option<TimeContextBlock1d>,
    /// GroupNorm on the (2D branch) output.
    gnorm: Option<GroupNorm>,
    /// GroupNorm on the 1D branch output (`dual_agg` only).
    gnorm_1d: Option<GroupNorm>,
    /// Frequency and channel sizes of the input map.
    f: usize,
    c: usize,
    /// Accumulated time stride of this stage.
    stt: usize,
    /// Separate outputs before and after the 1D block.
    dual: bool,
}

impl Stage {
    fn forward(&self, outputs: &[Tensor<3>]) -> Vec<Tensor<3>> {
        let x = self.agg.forward(outputs);
        let mut x = self.tconv.forward(to2d(x, self.f, self.c));
        for block in &self.blocks {
            x = block.forward(x);
        }
        if let Some(proj) = &self.proj {
            x = proj.forward(x);
        }
        let x = to1d(x);
        let norm = |n: &Option<GroupNorm>, y: Tensor<3>| match n {
            Some(n) => n.forward(y),
            None => y,
        };
        if self.dual {
            let block = self.block1d.as_ref().expect("dual stage has a 1D block");
            let x1 = block.forward(x.clone());
            vec![
                norm(&self.gnorm, upsample_time(x, self.stt)),
                norm(&self.gnorm_1d, upsample_time(x1, self.stt)),
            ]
        } else {
            let x = match &self.block1d {
                Some(block) => block.forward(x),
                None => x,
            };
            vec![norm(&self.gnorm, upsample_time(x, self.stt))]
        }
    }
}

/// The head applied after the final aggregation.
#[derive(Module, Debug)]
struct Head {
    conv2d: Option<Conv2d>,
    conv1d: Option<Conv1d>,
}

/// The ReDimNet2 backbone: `[B, 1, F, T]` spectrogram -> `[B, D, T]` frame features.
///
/// Reached through [`ReDimNet2::backbone`], for frame-level features.
#[derive(Module, Debug)]
pub struct Backbone {
    stem_conv: Conv2d,
    stem_norm: ChannelNorm,
    stem_gnorm: Option<GroupNorm>,
    stages: Vec<Stage>,
    fin_wght1d: Weight1d,
    head: Head,
    /// `Some((f, c))` when the output is returned as a 2D map.
    fin_2d: Option<(usize, usize)>,
    time_stride: usize,
}

impl Backbone {
    fn load(w: &mut Weights, cfg: &ModelConfig, device: &Device) -> Result<Self> {
        let p = "backbone";
        let (cap_c, cap_f) = (cfg.C, cfg.F);
        let cf = cap_c * cap_f;
        let groups = cfg.agg_gnorm_groups()?;
        let kind = cfg.block_1d_kind()?;
        let att = cfg.att_dos.clone().unwrap_or_default();

        let stem_w = w.get(&format!("{p}.stem.0.weight"), &[cap_c, 1, 3, 3])?;
        let stem_b = w.get(&format!("{p}.stem.0.bias"), &[cap_c])?;
        let stem_conv = conv2d(&stem_w, Some(&stem_b.data), [1, 1], [1, 1], 1, device);
        let stem_norm = ChannelNorm::load(w, &format!("{p}.stem.1"), cap_c, 1e-6, device)?;
        let stem_gnorm = if groups > 0 {
            Some(group_norm(
                w,
                &format!("{p}.stem_gnorm"),
                groups,
                cf,
                device,
            )?)
        } else {
            None
        };

        let (mut c, mut f, mut stt) = (cap_c, cap_f, 1usize);
        let mut feat_count = 1;
        let mut stages = Vec::new();
        for (i, setup) in cfg.stages_setup.iter().enumerate() {
            let (sf, st) = (setup.freq_stride(), setup.time_stride());
            let exp = setup.conv_exp();
            stt *= st;
            let dual = cfg.dual_agg && setup.att_block_red().is_some();
            let sp = if dual {
                format!("{p}.stage{i}_pre")
            } else {
                format!("{p}.stage{i}")
            };
            let mut idx = 0;
            let mut next = || {
                let k = format!("{sp}.{idx}");
                idx += 1;
                k
            };

            let agg = Weight1d::load(w, &next(), feat_count, cf, device)?;
            let _to2d = next();
            let (f_in, c_in) = (f, c);
            let cout = ((sf * c) as f64 * exp) as usize;
            let g = if cfg.compress_tconvs { gcd(c, cout) } else { 1 };
            let tk = next();
            let tw = w.get(&format!("{tk}.weight"), &[cout, c / g, sf, stt])?;
            let tb = w.get(&format!("{tk}.bias"), &[cout])?;
            let tconv = conv2d(&tw, Some(&tb.data), [sf, stt], [0, 0], g, device);
            c *= sf;
            f /= sf;
            let cexp = (c as f64 * exp) as usize;
            let mut blocks = Vec::new();
            for _ in 0..setup.num_blocks() {
                blocks.push(ResBasicBlock::load(w, &next(), cexp, device)?);
            }
            let proj = if exp != 1.0 {
                let k = next();
                let mut pw = w.get(&format!("{k}.0.weight"), &[c, cexp, 1, 1])?;
                let mut pb = w.get(&format!("{k}.0.bias"), &[c])?.data;
                let bn = w.batch_norm(&format!("{k}.1"), c, 1e-6)?;
                fold_affine(&mut pw, &mut pb, &bn);
                Some(conv2d(&pw, Some(&pb), [1, 1], [0, 0], 1, device))
            } else {
                None
            };
            let _to1d = next();

            let load_1d = |w: &mut Weights, prefix: &str, red: usize| {
                TimeContextBlock1d::load(w, prefix, cf, cf / red, kind, &att, device)
            };
            let (block1d, gnorm, gnorm_1d) = if dual {
                let red = setup.att_block_red().unwrap();
                let block = load_1d(w, &format!("{p}.stage{i}_1d"), red)?;
                let (g2, g1) = if groups > 0 {
                    (
                        Some(group_norm(
                            w,
                            &format!("{p}.stage{i}_up_2d.1"),
                            groups,
                            cf,
                            device,
                        )?),
                        Some(group_norm(
                            w,
                            &format!("{p}.stage{i}_up_1d.1"),
                            groups,
                            cf,
                            device,
                        )?),
                    )
                } else {
                    (None, None)
                };
                feat_count += 2;
                (Some(block), g2, g1)
            } else {
                let block = match setup.att_block_red() {
                    Some(red) => Some(load_1d(w, &next(), red)?),
                    None => None,
                };
                let _upsample = next();
                let gn = if groups > 0 {
                    Some(group_norm(w, &next(), groups, cf, device)?)
                } else {
                    None
                };
                feat_count += 1;
                (block, gn, None)
            };
            stages.push(Stage {
                agg,
                tconv,
                blocks,
                proj,
                block1d,
                gnorm,
                gnorm_1d,
                f: f_in,
                c: c_in,
                stt,
                dual,
            });
        }

        let fin_wght1d = Weight1d::load(w, &format!("{p}.fin_wght1d"), feat_count, cf, device)?;
        let mut head = Head {
            conv2d: None,
            conv1d: None,
        };
        let fin_2d = if cfg.return_2d_output {
            if let Some(out) = cfg.out_channels {
                let hw = w.get(&format!("{p}.head.weight"), &[out, c, 1, 1])?;
                let hb = w.get(&format!("{p}.head.bias"), &[out])?;
                head.conv2d = Some(conv2d(&hw, Some(&hb.data), [1, 1], [0, 0], 1, device));
            }
            Some((f, c))
        } else {
            if let Some(out) = cfg.out_channels {
                let hw = w.get(&format!("{p}.head.weight"), &[out, cf, 1])?;
                let hb = w.get(&format!("{p}.head.bias"), &[out])?;
                head.conv1d = Some(conv1d(&hw, Some(&hb.data), 1, 1, device));
            }
            None
        };
        Ok(Self {
            stem_conv,
            stem_norm,
            stem_gnorm,
            stages,
            fin_wght1d,
            head,
            fin_2d,
            time_stride: stt.max(1),
        })
    }

    /// `[B, 1, F, T]` -> `[B, D, T']` with `T' = T` rounded down to a multiple of the time
    /// stride.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<3> {
        let [b, _, _, t] = x.dims();
        let t = t / self.time_stride * self.time_stride;
        let x = x.narrow(3, 0, t);
        let mut x = to1d(self.stem_norm.forward(self.stem_conv.forward(x)));
        if let Some(gn) = &self.stem_gnorm {
            x = gn.forward(x);
        }
        let mut outputs = vec![x];
        for stage in &self.stages {
            let new = stage.forward(&outputs);
            outputs.extend(new);
        }
        let x = self.fin_wght1d.forward(&outputs);
        match self.fin_2d {
            Some((f, c)) => {
                let mut y = to2d(x, f, c);
                if let Some(head) = &self.head.conv2d {
                    y = head.forward(y);
                }
                // `out.reshape(bs, C*F, T)`: channel-major, unlike `to1d`.
                let [_, c2, f2, t2] = y.dims();
                y.reshape([b, c2 * f2, t2])
            }
            None => match &self.head.conv1d {
                Some(head) => head.forward(x),
                None => x,
            },
        }
    }
}

/// A ReDimNet2 speaker-embedding model (`ReDimNet2Wrap` in the reference implementation):
/// 16 kHz waveform in, speaker embedding out.
///
/// Load one with [`from_pytorch`](Self::from_pytorch), then call [`embed`](Self::embed) for a
/// single waveform or [`forward`](Self::forward) for a batch. It is a Burn
/// [`Module`], so it can also be moved between devices or saved with `burn-store`.
#[derive(Module, Debug)]
pub struct ReDimNet2 {
    frontend: TfMelBanks,
    backbone: Backbone,
    pool: Astp,
    /// The final linear layer with the preceding BatchNorm folded in.
    linear: Linear,
    /// BatchNorm after the embedding (`emb_bn`).
    bn2: Option<Affine>,
    #[module(skip)]
    config: ModelConfig,
}

impl ReDimNet2 {
    /// Loads a model from a checkpoint released by
    /// [PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2#model-zoo) (a `.pt` file
    /// with `model_config` and `state_dict`), e.g. `b6-vox2-lm.pt`.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be read, [`Error::Checkpoint`] if it is not a
    /// ReDimNet2 checkpoint or its tensors do not fit its configuration, and
    /// [`Error::Unsupported`] if the configuration uses an option this crate does not
    /// implement.
    pub fn from_pytorch(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        std::fs::metadata(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let config = ModelConfig::from_pytorch(path)?;
        let mut weights = Weights::from_pytorch(path)?;
        let model = Self::from_weights(&mut weights, config, device)?;
        weights.finish()?;
        Ok(model)
    }

    pub(crate) fn from_weights(
        w: &mut Weights,
        config: ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        config.validate()?;
        let frontend = TfMelBanks::load(w, &config, device)?;
        let backbone = Backbone::load(w, &config, device)?;
        let pool_dim = match (config.out_channels, config.return_2d_output) {
            (None, _) => config.C * config.F,
            (Some(out), true) => config.F / config.freq_stride() * out,
            (Some(out), false) => out,
        };
        let pool = Astp::load(w, "pool", pool_dim, config.global_context_att, device)?;
        let d2 = 2 * pool_dim;
        let e = config.embed_dim;
        let bn = w.batch_norm("bn", d2, 1e-5)?;
        let lw = w.get("linear.weight", &[e, d2])?;
        let lb = w.get("linear.bias", &[e])?;
        // linear(bn(x)) = (W * scale) x + (W shift + b).
        let mut fw = lw.data.clone();
        let mut fb = lb.data.clone();
        for o in 0..e {
            let mut acc = fb[o] as f64;
            for i in 0..d2 {
                acc += lw.data[o * d2 + i] as f64 * bn.shift[i] as f64;
                fw[o * d2 + i] *= bn.scale[i];
            }
            fb[o] = acc as f32;
        }
        let linear = linear(&Raw::new(vec![e, d2], fw), Some(&fb), device);
        let bn2 = if config.emb_bn {
            Some(Affine::new(&w.batch_norm("bn2", e, 1e-5)?, device))
        } else {
            None
        };
        Ok(Self {
            frontend,
            backbone,
            pool,
            linear,
            bn2,
            config,
        })
    }

    /// The checkpoint's configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The log-mel front end.
    pub fn frontend(&self) -> &TfMelBanks {
        &self.frontend
    }

    /// The backbone, for frame-level features.
    pub fn backbone(&self) -> &Backbone {
        &self.backbone
    }

    /// Size of the speaker embedding (192 for the released models).
    pub fn embed_dim(&self) -> usize {
        self.config.embed_dim
    }

    /// Sample rate of the input waveform, in Hz (16000 for the released models).
    pub fn sample_rate(&self) -> usize {
        self.config.spec_params.sample_rate
    }

    /// The shortest input, in samples, the model accepts (a few hundred milliseconds).
    /// Embeddings of utterances shorter than a second or two are much less reliable.
    pub fn min_samples(&self) -> usize {
        let hop = self.config.hop_length;
        let win = self.config.spec_params.win_length;
        let frames = self.backbone.time_stride.max(1);
        let pad_right = self.config.pad_right_samples.unwrap_or(0);
        (win + (frames - 1) * hop)
            .saturating_sub(2 * (hop / 2))
            .saturating_sub(pad_right)
            .max(2)
    }

    /// The device the weights live on.
    pub fn device(&self) -> Device {
        self.linear.weight.val().device()
    }

    /// Log-mel features of a batch of waveforms, `[B, N]` -> `[B, F, T]`, one frame per
    /// hop (10 ms).
    pub fn features(&self, wav: Tensor<2>) -> Tensor<3> {
        self.frontend.forward(wav)
    }

    /// Speaker embeddings of a batch of equal-length waveforms, `[B, N]` -> `[B, embed_dim]`.
    ///
    /// The waveforms must be sampled at [`sample_rate`](Self::sample_rate) and hold at least
    /// [`min_samples`](Self::min_samples) samples. Embeddings are not normalised; compare them
    /// with [`cosine_similarity`](crate::cosine_similarity).
    ///
    /// # Panics
    ///
    /// If the waveforms are shorter than [`min_samples`](Self::min_samples).
    ///
    /// ```no_run
    /// use redimnet::Device;
    /// use redimnet::burn::tensor::{Tensor, TensorData};
    /// # fn main() -> redimnet::Result<()> {
    /// let device = Device::default();
    /// let model = redimnet::ReDimNet2::from_pytorch("b0-vox2-lm.pt", &device)?;
    /// let samples = vec![0.0f32; 2 * 32_000]; // two 2 s waveforms, row-major
    /// let wav = Tensor::<2>::from_data(TensorData::new(samples, [2, 32_000]), &device);
    /// let embeddings = model.forward(wav); // [2, 192]
    /// # Ok(())
    /// # }
    /// ```
    pub fn forward(&self, wav: Tensor<2>) -> Tensor<2> {
        let wav = match self.config.pad_right_samples {
            Some(p) if p > 0 => wav.pad([(0, p)], burn::tensor::ops::PadMode::Constant(0.0)),
            _ => wav,
        };
        let feats = self.features(wav).unsqueeze_dim::<4>(1);
        let mut out = self.backbone.forward(feats);
        if let Some(offset) = self.config.before_pool_offset {
            let [_, _, t] = out.dims();
            out = out.narrow(2, offset, t - offset);
        }
        let mut emb = self.linear.forward(self.pool.forward(out));
        if let Some(bn2) = &self.bn2 {
            emb = bn2.forward(emb);
        }
        emb
    }

    /// Speaker embedding of one waveform (mono, at [`sample_rate`](Self::sample_rate)).
    ///
    /// # Errors
    ///
    /// [`Error::TooShort`] if the waveform has fewer than
    /// [`min_samples`](Self::min_samples) samples.
    pub fn embed(&self, samples: &[f32]) -> Result<Vec<f32>> {
        if samples.len() < self.min_samples() {
            return Err(Error::TooShort {
                samples: samples.len(),
                min: self.min_samples(),
            });
        }
        let wav = Tensor::<2>::from_data(
            TensorData::new(samples.to_vec(), [1, samples.len()]),
            &self.device(),
        );
        let emb = self.forward(wav);
        emb.into_data()
            .try_into_vec::<f32>()
            .map_err(|e| Error::Backend(format!("{e:?}")))
    }
}
