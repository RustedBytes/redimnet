//! [ReDimNet2](https://github.com/PalabraAI/redimnet2) speaker embeddings in pure Rust, on
//! [Burn](https://burn.dev).
//!
//! ReDimNet2 ([paper](https://arxiv.org/abs/2603.11841)) turns an utterance into a
//! fixed-size speaker embedding; the cosine similarity of two embeddings says how likely the
//! two utterances are from the same speaker. This crate runs the released models for
//! inference. The PyTorch checkpoints load as they are: the model configuration and the
//! weights are both read from the `.pt` file, with no conversion step and no Python.
//!
//! # Example
//!
//! ```no_run
//! use redimnet::{Device, ReDimNet2, audio, cosine_similarity};
//!
//! # fn main() -> redimnet::Result<()> {
//! // https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vox2-lm.pt
//! let model = ReDimNet2::from_pytorch("b6-vox2-lm.pt", &Device::default())?;
//!
//! // Mono, any sample rate: resampled to the 16 kHz the model expects.
//! let a = audio::read_wav_at("a.wav", model.sample_rate() as u32)?;
//! let b = audio::read_wav_at("b.wav", model.sample_rate() as u32)?;
//!
//! let score = cosine_similarity(&model.embed(&a)?, &model.embed(&b)?);
//! println!("same-speaker score: {score:.3}");
//! # Ok(())
//! # }
//! ```
//!
//! For batches, [`ReDimNet2::forward`] takes a `[batch, samples]` tensor of equal-length
//! waveforms and returns `[batch, embed_dim]`.
//!
//! # Models
//!
//! The checkpoints are GitHub release assets of the reference implementation;
//! [`pretrained_url`] gives their URLs. `lm` (large-margin fine-tuning) is the variant to use
//! for verification, `ptn` is the pretrained one.
//!
//! | Model | Params | Datasets | Vox1-O EER (`lm`, vox2) |
//! |:---|:---:|:---|:---:|
//! | `b0` | 1.1M | `vox2` | 1.04 % |
//! | `b1` | 2.1M | `vox2` | 0.78 % |
//! | `b2` | 3.6M | `vox2` | 0.57 % |
//! | `b3` | 4.1M | `vox2`, `vb2+vox2+cnc2_v0` | 0.42 % |
//! | `b4` | 6.6M | `vox2` | 0.37 % |
//! | `b5` | 8.9M | `vox2` | 0.33 % |
//! | `b6` | 12.3M | `vox2`, `vb2+vox2_v0`, `vb2+vox2+cnc2_v0` | 0.29 % |
//!
//! Every released checkpoint gives the embeddings of the PyTorch implementation to within
//! 5e-5 (cosine similarity 1.0000000).
//!
//! # Features
//!
//! | Feature | |
//! |:---|:---|
//! | `flex` (default) | Pure-Rust CPU backend, SIMD and multithreaded |
//! | `apple-amx` | `flex` with matrix products on the Apple AMX coprocessor (M1-M3) |
//! | `wgpu` | GPUs through wgpu (Vulkan, Metal, DirectX 12) |
//! | `metal` | Apple GPUs through Metal |
//! | `cuda` | NVIDIA GPUs through CUDA |
//! | `fusion` | GPU kernel fusion |
//! | `autotune` | GPU kernel autotuning: much faster once tuned, but each process spends tens of seconds tuning on first use, so it suits long-running services |
//! | `wav` (default) | [`audio::read_wav`] and [`audio::read_wav_at`] |
//!
//! Pick the backend at run time with the [`Device`] passed to [`ReDimNet2::from_pytorch`]:
//! `Device::flex()`, `Device::wgpu(..)`, `Device::metal()`, `Device::cuda(0)`; `Device::default()` is the first
//! one compiled in. The crate re-exports [`burn`], so the tensor API is at hand without
//! depending on the matching Burn pre-release yourself.
//!
//! # Scope
//!
//! The front end of every released model (TF-style log-mel), the backbone with its 2D and 1D
//! blocks (`basic_resnet`; `conv+att`, `att`, `conv`, `fc`), `agg_gnorm`, `dual_agg`, the
//! attentive statistics pooling and the embedding layer. A checkpoint that uses an option
//! outside this set is refused with [`Error::Unsupported`] when it is loaded. Training and
//! SpecAugment are not implemented.

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod audio;
pub mod config;
mod error;
mod features;
mod layers;
mod model;
mod weights;

pub use burn;
/// A compute device (backend and device index), re-exported from Burn.
pub use burn::tensor::Device;
pub use config::ModelConfig;
pub use error::{Error, Result};
pub use features::TfMelBanks;
pub use model::{Backbone, ReDimNet2};

/// Base URL of the released checkpoints.
pub const RELEASE_URL: &str = "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0";

/// URL of a released checkpoint.
///
/// `model`: `b0`..`b6`; `dataset`: `vox2`, `vb2+vox2_v0` (b6) or `vb2+vox2+cnc2_v0` (b3, b6);
/// `train_type`: `ptn` (pretraining) or `lm` (large-margin fine-tuning, recommended). The
/// combination is not checked.
///
/// ```
/// assert_eq!(
///     redimnet::pretrained_url("b6", "vox2", "lm"),
///     "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vox2-lm.pt"
/// );
/// ```
pub fn pretrained_url(model: &str, dataset: &str, train_type: &str) -> String {
    format!("{RELEASE_URL}/{model}-{dataset}-{train_type}.pt")
}

/// Cosine similarity of two embeddings, the score used for speaker verification.
///
/// In `[-1, 1]`; higher means more likely the same speaker. Pick the decision threshold on
/// your own data (same-speaker pairs typically score well above 0.5 with the `lm` models).
///
/// # Panics
///
/// If the embeddings have different lengths.
///
/// ```
/// let s = redimnet::cosine_similarity(&[1.0, 0.0], &[1.0, 1.0]);
/// assert!((s - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
/// ```
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "embeddings of different sizes");
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}
