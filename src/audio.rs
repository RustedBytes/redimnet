//! Reading WAV files and resampling.
//!
//! The model expects mono samples in `[-1, 1]` at [`ReDimNet2::sample_rate`]
//! (16 kHz). [`read_wav_at`] gives exactly that from any WAV file; [`resample`] converts
//! samples you decoded yourself.
//!
//! [`ReDimNet2::sample_rate`]: crate::ReDimNet2::sample_rate

#[cfg(feature = "wav")]
use std::path::Path;

#[cfg(feature = "wav")]
use crate::{Error, Result};

/// Mono `f32` samples of a WAV file and its sample rate (feature `wav`). Multi-channel files are averaged
/// to mono; integer samples are scaled to `[-1, 1)`.
#[cfg(feature = "wav")]
#[cfg_attr(docsrs, doc(cfg(feature = "wav")))]
pub fn read_wav(path: impl AsRef<Path>) -> Result<(Vec<f32>, u32)> {
    let path = path.as_ref();
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| Error::Audio(format!("{}: {e}", path.display())))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()
        }
    }
    .map_err(|e| Error::Audio(format!("{}: {e}", path.display())))?;
    let mono = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

/// Resamples `samples` from `from` Hz to `to` Hz.
///
/// The same band-limited sinc interpolation as `torchaudio.functional.resample` with its
/// defaults (Hann window, `lowpass_filter_width=6`, `rolloff=0.99`), so the result matches
/// what the reference pipeline gets from torchaudio.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    assert!(from > 0 && to > 0, "sample rates must be positive");
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(from as u64, to as u64);
    let (orig, new) = ((from as u64 / g) as usize, (to as u64 / g) as usize);
    const WIDTH: f64 = 6.0;
    const ROLLOFF: f64 = 0.99;
    let base_freq = orig.min(new) as f64 * ROLLOFF;
    let width = (WIDTH * orig as f64 / base_freq).ceil() as usize;
    let taps = 2 * width + orig;
    let scale = base_freq / orig as f64;
    // kernels[j][k]: output phase j, input tap k.
    let mut kernels = vec![0f32; new * taps];
    for j in 0..new {
        for k in 0..taps {
            let idx = (k as f64 - width as f64) / orig as f64;
            let t = ((-(j as f64) / new as f64 + idx) * base_freq).clamp(-WIDTH, WIDTH);
            let window = (t * std::f64::consts::PI / WIDTH / 2.0).cos().powi(2);
            let t = t * std::f64::consts::PI;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            kernels[j * taps + k] = (sinc * window * scale) as f32;
        }
    }
    let n = samples.len();
    let target = (new as u64 * n as u64).div_ceil(orig as u64) as usize;
    // The input padded with `width` zeros on the left and `width + orig` on the right.
    let at = |i: isize| -> f32 {
        if i < 0 || i as usize >= n {
            0.0
        } else {
            samples[i as usize]
        }
    };
    let mut out = Vec::with_capacity(target);
    'frames: for frame in 0.. {
        let start = (frame * orig) as isize - width as isize;
        for j in 0..new {
            if out.len() == target {
                break 'frames;
            }
            let kernel = &kernels[j * taps..(j + 1) * taps];
            let acc: f32 = kernel
                .iter()
                .enumerate()
                .map(|(k, &w)| w * at(start + k as isize))
                .sum();
            out.push(acc);
        }
    }
    out
}

/// Mono samples of a WAV file at `sample_rate` Hz, resampled if the file has another rate
/// (feature `wav`).
#[cfg(feature = "wav")]
#[cfg_attr(docsrs, doc(cfg(feature = "wav")))]
pub fn read_wav_at(path: impl AsRef<Path>, sample_rate: u32) -> Result<Vec<f32>> {
    let (samples, sr) = read_wav(path)?;
    Ok(resample(&samples, sr, sample_rate))
}
