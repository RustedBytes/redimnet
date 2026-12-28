//! Compares the Rust model with a reference dumped by `scripts/make_reference.py`.
//!
//! `cargo run --release --example compare -- weights/pt/b0-vox2-lm.pt crates/redimnet/tests/data/b0-vox2-lm`

use std::path::Path;
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use redimnet::{ReDimNet2, cosine_similarity};

fn read_f32(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (ckpt, dir) = (Path::new(&args[0]), Path::new(&args[1]));
    let device = Device::default();
    let t0 = Instant::now();
    let model = ReDimNet2::from_pytorch(ckpt, &device)?;
    println!("loaded {} in {:.2?}", ckpt.display(), t0.elapsed());

    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let signal = meta["signal"].as_str().expect("meta.json names the signal");
    let wav = read_f32(&dir.join("..").join("signals").join(signal));
    let feat_ref = read_f32(&dir.join("feat.f32"));
    let emb_ref = read_f32(&dir.join("emb.f32"));

    let x = Tensor::<2>::from_data(TensorData::new(wav.clone(), [1, wav.len()]), &device);
    let feat: Vec<f32> = model.features(x).into_data().try_into_vec()?;
    println!(
        "features: max |diff| = {:.3e}",
        max_abs_diff(&feat, &feat_ref)
    );

    let t0 = Instant::now();
    let emb = model.embed(&wav)?;
    let dt = t0.elapsed();
    let t0 = Instant::now();
    let _ = model.embed(&wav)?;
    let dt2 = t0.elapsed();
    let norm = emb_ref.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!(
        "embedding: max |diff| = {:.3e} (|ref| = {norm:.2}), cosine = {:.7}, first run {dt:.2?}, second {dt2:.2?}",
        max_abs_diff(&emb, &emb_ref),
        cosine_similarity(&emb, &emb_ref)
    );
    Ok(())
}
