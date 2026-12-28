//! The `TFMelBanks` front end: waveform -> log-mel spectrogram, mean-normalised over time.
//!
//! Waveform normalisation, pre-emphasis, a windowed DFT done as a matrix product (the
//! reference does it with two `conv1d`s), power spectrum, mel filterbank, log and per-band
//! mean removal. The DFT kernels and the filterbank are read from the checkpoint, so they
//! match the reference bit for bit.

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::Result;
use crate::config::ModelConfig;
use crate::weights::{Raw, Weights};

const EPS: f64 = 1e-8;

/// The log-mel front end of the TF-style models.
#[derive(Module, Debug)]
pub struct TfMelBanks {
    /// Windowed DFT, `[win_length, 2 * n_fft/2]`: real parts then imaginary parts.
    dft: Param<Tensor<2>>,
    /// Mel filterbank, `[n_fft/2, n_mels]`.
    mel: Param<Tensor<2>>,
    /// Pre-emphasis coefficient (0: off).
    preemph: f64,
    norm_signal: bool,
    win_length: usize,
    hop_length: usize,
    n_mels: usize,
}

impl TfMelBanks {
    pub(crate) fn load(w: &mut Weights, cfg: &ModelConfig, device: &Device) -> Result<Self> {
        let sp = &cfg.spec_params;
        let (win, bins, n_mels) = (sp.win_length, sp.n_fft / 2, cfg.F);
        // `spec.torchfbank` is Sequential(NormalizeAudio|Identity, PreEmphasis|Identity, SpectralFeaturesTF).
        let preemph = if sp.do_preemph {
            let f = w.get("spec.torchfbank.1.flipped_filter", &[1, 1, 2])?;
            -(f.data[0] as f64)
        } else {
            0.0
        };
        let re = w.get("spec.torchfbank.2.real_kernel_pt", &[bins, 1, win])?;
        let im = w.get("spec.torchfbank.2.image_kernel_pt", &[bins, 1, win])?;
        let mut dft = vec![0f32; win * 2 * bins];
        for k in 0..win {
            for j in 0..bins {
                dft[k * 2 * bins + j] = re.data[j * win + k];
                dft[k * 2 * bins + bins + j] = im.data[j * win + k];
            }
        }
        let mb = w.get("spec.torchfbank.2.melbanks_pt", &[n_mels, bins, 1])?;
        let mut mel = vec![0f32; bins * n_mels];
        for m in 0..n_mels {
            for j in 0..bins {
                mel[j * n_mels + m] = mb.data[m * bins + j];
            }
        }
        Ok(Self {
            dft: Raw::new(vec![win, 2 * bins], dft).param([win, 2 * bins], device),
            mel: Raw::new(vec![bins, n_mels], mel).param([bins, n_mels], device),
            preemph,
            norm_signal: sp.norm_signal,
            win_length: win,
            hop_length: cfg.hop_length,
            n_mels,
        })
    }

    /// Number of frames for `samples` input samples.
    pub fn num_frames(&self, samples: usize) -> usize {
        let padded = samples + 2 * (self.hop_length / 2);
        if padded < self.win_length {
            0
        } else {
            (padded - self.win_length) / self.hop_length + 1
        }
    }

    /// `[B, N]` samples -> `[B, n_mels, T]` features.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<3> {
        let [b, n] = x.dims();
        let mut x = x;
        if self.norm_signal {
            let mean = x.clone().mean_dim(1);
            let x0 = x - mean;
            let std = x0.clone().square().mean_dim(1).sqrt();
            x = x0 / (std + EPS);
        }
        if self.preemph != 0.0 {
            // F.pad(x, (1, 0), 'reflect') then [-coef, 1]: y[t] = x[t] - coef * x[t-1], x[-1] = x[1].
            let prev = Tensor::cat(
                vec![x.clone().narrow(1, 1, 1), x.clone().narrow(1, 0, n - 1)],
                1,
            );
            x = x - prev * self.preemph;
        }
        let pad = self.hop_length / 2;
        let x = x.pad([(pad, pad)], burn::tensor::ops::PadMode::Constant(0.0));
        let frames: Tensor<3> = x.unfold(1, self.win_length, self.hop_length); // [B, T, win]
        let [_, t, _] = frames.dims();
        let spec = frames
            .reshape([b * t, self.win_length])
            .matmul(self.dft.val());
        let [_, two_bins] = spec.dims();
        let bins = two_bins / 2;
        let re = spec.clone().narrow(1, 0, bins);
        let im = spec.narrow(1, bins, bins);
        let power = (re.square() + im.square()).clamp(EPS, 1.0 / EPS);
        let mel = power.matmul(self.mel.val()).clamp(EPS, 1.0 / EPS);
        let feat = (mel + EPS)
            .log()
            .reshape([b, t, self.n_mels])
            .swap_dims(1, 2);
        let mean = feat.clone().mean_dim(2);
        feat - mean
    }
}
