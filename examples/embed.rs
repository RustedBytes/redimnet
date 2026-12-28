//! Speaker embeddings of WAV files and their pairwise cosine similarities.
//!
//! ```text
//! cargo run --release --example embed -- --model b6-vox2-lm.pt a.wav b.wav c.wav
//! ```

use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use redimnet::{Device, ReDimNet2, audio, cosine_similarity};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Backend {
    /// Pure-Rust CPU backend.
    #[cfg(feature = "flex")]
    Flex,
    /// NVIDIA GPU (build with `--features cuda`).
    #[cfg(feature = "cuda")]
    Cuda,
    /// Any GPU through wgpu (build with `--features wgpu`).
    #[cfg(feature = "wgpu")]
    Wgpu,
    /// Apple GPU through Metal (build with `--features metal`).
    #[cfg(feature = "metal")]
    Metal,
}

impl Backend {
    fn device(self) -> Device {
        match self {
            #[cfg(feature = "flex")]
            Self::Flex => Device::flex(),
            #[cfg(feature = "cuda")]
            Self::Cuda => Device::cuda(0),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => Device::wgpu(Default::default()),
            #[cfg(feature = "metal")]
            Self::Metal => Device::metal(),
        }
    }
}

#[derive(Parser)]
#[command(about = "ReDimNet2 speaker embeddings and similarity scores")]
struct Args {
    /// A ReDimNet2 checkpoint (`.pt`), e.g. from
    /// https://github.com/PalabraAI/redimnet2/releases
    #[arg(long, short)]
    model: PathBuf,
    /// Compute backend (default: the first one compiled in).
    #[arg(long, short)]
    backend: Option<Backend>,
    /// Write the embeddings to this file as JSON lines (`{"file": ..., "embedding": [...]}`).
    #[arg(long)]
    output: Option<PathBuf>,
    /// WAV files (any sample rate; resampled to 16 kHz, mixed down to mono).
    #[arg(required = true)]
    wavs: Vec<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = match args.backend {
        Some(b) => b.device(),
        None => Device::default(),
    };
    let t0 = Instant::now();
    let model = ReDimNet2::from_pytorch(&args.model, &device)?;
    eprintln!("loaded {} in {:.2?}", args.model.display(), t0.elapsed());

    let mut embeddings = Vec::new();
    let mut lines = String::new();
    for path in &args.wavs {
        let samples = audio::read_wav_at(path, model.sample_rate() as u32)?;
        let t0 = Instant::now();
        let emb = model.embed(&samples)?;
        eprintln!(
            "{}: {:.2} s of audio in {:.2?}",
            path.display(),
            samples.len() as f64 / model.sample_rate() as f64,
            t0.elapsed()
        );
        if args.output.is_some() {
            let line = serde_json::json!({"file": path, "embedding": emb});
            lines.push_str(&line.to_string());
            lines.push('\n');
        }
        embeddings.push(emb);
    }
    if let Some(out) = &args.output {
        std::fs::write(out, lines)?;
    }

    if embeddings.len() > 1 {
        println!("cosine similarity:");
        for (i, a) in embeddings.iter().enumerate() {
            let row: Vec<String> = embeddings
                .iter()
                .map(|b| format!("{:6.3}", cosine_similarity(a, b)))
                .collect();
            println!("{} {}", row.join(" "), args.wavs[i].display());
        }
    }
    Ok(())
}
