//! Reading the tensors of a PyTorch checkpoint and turning them into Burn modules.
//!
//! The model is built straight from the checkpoint: every layer takes its parameters by their
//! PyTorch name, checks their shape, and folds inference-time constants (BatchNorm statistics,
//! softmaxed aggregation weights) into them on the host before uploading.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv2d};
use burn::nn::{Linear, PaddingConfig1d, PaddingConfig2d};
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::pytorch_reader::{self, PytorchReader};

use crate::{Error, Result};

/// A host-side tensor: row-major `f32` data and its shape.
#[derive(Debug, Clone)]
pub(crate) struct Raw {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Raw {
    pub(crate) fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len());
        Self { shape, data }
    }

    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    /// Uploads to `device` with rank `D` (the shape is reshaped as given).
    pub(crate) fn tensor<const D: usize>(&self, shape: [usize; D], device: &Device) -> Tensor<D> {
        assert_eq!(shape.iter().product::<usize>(), self.data.len());
        Tensor::from_data(TensorData::new(self.data.clone(), shape), device)
    }

    pub(crate) fn param<const D: usize>(
        &self,
        shape: [usize; D],
        device: &Device,
    ) -> Param<Tensor<D>> {
        Param::from_tensor(self.tensor(shape, device))
    }

    pub(crate) fn param1(&self, device: &Device) -> Param<Tensor<1>> {
        self.param([self.len()], device)
    }
}

/// BatchNorm statistics folded into `y = x * scale + shift`.
#[derive(Debug, Clone)]
pub(crate) struct BnAffine {
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

/// The tensors of a checkpoint's `state_dict`, handed out by name.
pub(crate) struct Weights {
    tensors: HashMap<String, pytorch_reader::Tensor>,
    used: BTreeSet<String>,
}

impl Weights {
    pub(crate) fn from_pytorch(path: &Path) -> Result<Self> {
        let reader = PytorchReader::with_top_level_key(path, "state_dict")
            .or_else(|_| PytorchReader::new(path))
            .map_err(|e| Error::Checkpoint(format!("{}: {e}", path.display())))?;
        Ok(Self {
            tensors: reader.into_tensors(),
            used: BTreeSet::new(),
        })
    }

    pub(crate) fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    /// The tensor `key`, which must have `shape`.
    pub(crate) fn get(&mut self, key: &str, shape: &[usize]) -> Result<Raw> {
        let t = self
            .tensors
            .get(key)
            .ok_or_else(|| Error::Checkpoint(format!("missing tensor {key}")))?;
        if t.shape() != shape {
            return Err(Error::Checkpoint(format!(
                "tensor {key} has shape {:?}, expected {shape:?}",
                t.shape()
            )));
        }
        let bytes = t
            .read()
            .map_err(|e| Error::Checkpoint(format!("reading {key}: {e}")))?;
        use pytorch_reader::DType;
        let data: Vec<f32> = match t.dtype() {
            DType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect(),
            DType::F64 => bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_ne_bytes(*b) as f32)
                .collect(),
            DType::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half_to_f32(u16::from_ne_bytes(*b)))
                .collect(),
            DType::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_ne_bytes(*b) as u32) << 16))
                .collect(),
            other => {
                return Err(Error::Checkpoint(format!(
                    "tensor {key} has dtype {other:?}, expected a float type"
                )));
            }
        };
        self.used.insert(key.to_string());
        Ok(Raw::new(shape.to_vec(), data))
    }

    /// BatchNorm `{prefix}.{weight,bias,running_mean,running_var}` as scale and shift.
    pub(crate) fn batch_norm(&mut self, prefix: &str, c: usize, eps: f64) -> Result<BnAffine> {
        let w = self.get(&format!("{prefix}.weight"), &[c])?;
        let b = self.get(&format!("{prefix}.bias"), &[c])?;
        let m = self.get(&format!("{prefix}.running_mean"), &[c])?;
        let v = self.get(&format!("{prefix}.running_var"), &[c])?;
        let num_batches = format!("{prefix}.num_batches_tracked");
        if self.contains(&num_batches) {
            self.used.insert(num_batches);
        }
        let mut scale = Vec::with_capacity(c);
        let mut shift = Vec::with_capacity(c);
        for i in 0..c {
            let s = w.data[i] as f64 / (v.data[i] as f64 + eps).sqrt();
            scale.push(s as f32);
            shift.push((b.data[i] as f64 - m.data[i] as f64 * s) as f32);
        }
        Ok(BnAffine { scale, shift })
    }

    /// Fails if the checkpoint holds tensors no layer asked for: a sign that the
    /// configuration and the weights disagree.
    pub(crate) fn finish(self) -> Result<()> {
        let unused: Vec<_> = self
            .tensors
            .keys()
            .filter(|k| !self.used.contains(*k) && !k.ends_with("num_batches_tracked"))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if unused.is_empty() {
            Ok(())
        } else {
            Err(Error::Checkpoint(format!(
                "{} tensors were not used by the model: {}",
                unused.len(),
                unused.join(", ")
            )))
        }
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalise.
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Folds a per-output-channel affine (a BatchNorm that follows the convolution) into the
/// convolution's weight `[out, ...]` and bias.
pub(crate) fn fold_affine(weight: &mut Raw, bias: &mut [f32], bn: &BnAffine) {
    let out = weight.shape[0];
    let per = weight.len() / out;
    for o in 0..out {
        for w in &mut weight.data[o * per..(o + 1) * per] {
            *w *= bn.scale[o];
        }
        bias[o] = bias[o] * bn.scale[o] + bn.shift[o];
    }
}

/// A `Conv1d` from its weight `[out, in/groups, k]` and bias.
pub(crate) fn conv1d(
    weight: &Raw,
    bias: Option<&[f32]>,
    groups: usize,
    dilation: usize,
    device: &Device,
) -> Conv1d {
    let [o, i, k] = weight.shape[..] else {
        panic!("conv1d weight must be 3D")
    };
    let pad = dilation * (k - 1) / 2;
    Conv1d {
        weight: weight.param([o, i, k], device),
        bias: bias.map(|b| Raw::new(vec![b.len()], b.to_vec()).param1(device)),
        stride: 1,
        kernel_size: k,
        dilation,
        groups,
        padding: PaddingConfig1d::Explicit(pad, pad),
    }
}

/// A `Conv2d` from its weight `[out, in/groups, kh, kw]` and bias.
pub(crate) fn conv2d(
    weight: &Raw,
    bias: Option<&[f32]>,
    stride: [usize; 2],
    padding: [usize; 2],
    groups: usize,
    device: &Device,
) -> Conv2d {
    let [o, i, kh, kw] = weight.shape[..] else {
        panic!("conv2d weight must be 4D")
    };
    Conv2d {
        weight: weight.param([o, i, kh, kw], device),
        bias: bias.map(|b| Raw::new(vec![b.len()], b.to_vec()).param1(device)),
        stride,
        kernel_size: [kh, kw],
        dilation: [1, 1],
        groups,
        padding: PaddingConfig2d::Explicit(padding[0], padding[1], padding[0], padding[1]),
    }
}

/// A `Linear` from a PyTorch weight `[out, in]` (Burn stores `[in, out]`).
pub(crate) fn linear(weight: &Raw, bias: Option<&[f32]>, device: &Device) -> Linear {
    let [o, i] = weight.shape[..] else {
        panic!("linear weight must be 2D")
    };
    let mut t = vec![0f32; o * i];
    for r in 0..o {
        for c in 0..i {
            t[c * o + r] = weight.data[r * i + c];
        }
    }
    Linear {
        weight: Raw::new(vec![i, o], t).param([i, o], device),
        bias: bias.map(|b| Raw::new(vec![b.len()], b.to_vec()).param1(device)),
    }
}
