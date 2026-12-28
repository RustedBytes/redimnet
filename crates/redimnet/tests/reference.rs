//! Compares the Rust model with outputs of the reference PyTorch implementation.
//!
//! The references in `tests/data` come from `scripts/make_reference.py`. The checkpoints are
//! not in the repository: a model test looks for `weights/pt/<name>.pt` (released models) or
//! `weights/random/<name>.pt` (random-weight models from `scripts/make_random_checkpoint.py`)
//! under `$REDIMNET_WEIGHTS` (default: `weights/` at the workspace root) and is skipped when
//! it is missing.

use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use redimnet::{ReDimNet2, audio::resample, cosine_similarity};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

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
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn checkpoint(name: &str) -> Option<PathBuf> {
    let root = std::env::var_os("REDIMNET_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../weights"));
    let path = match name.strip_prefix("random-") {
        Some(random) => root.join("random").join(format!("{random}.pt")),
        None => root.join("pt").join(format!("{name}.pt")),
    };
    path.exists().then_some(path)
}

fn check_reference(name: &str) -> bool {
    let Some(ckpt) = checkpoint(name) else {
        eprintln!("skipping {name}: checkpoint not found");
        return false;
    };
    let dir = data_dir().join(name);
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
    let signal = meta["signal"].as_str().unwrap();
    let wav = read_f32(&data_dir().join("signals").join(signal));
    let feat_ref = read_f32(&dir.join("feat.f32"));
    let emb_ref = read_f32(&dir.join("emb.f32"));

    let device = Device::default();
    let model = ReDimNet2::from_pytorch(&ckpt, &device).unwrap();
    let x = Tensor::<2>::from_data(TensorData::new(wav.clone(), [1, wav.len()]), &device);
    let feat: Vec<f32> = model.features(x).into_data().try_into_vec().unwrap();
    let feat_diff = max_abs_diff(&feat, &feat_ref);
    assert!(feat_diff < 5e-4, "{name}: features differ by {feat_diff}");

    let emb = model.embed(&wav).unwrap();
    let norm = emb_ref.iter().map(|v| v * v).sum::<f32>().sqrt();
    let diff = max_abs_diff(&emb, &emb_ref);
    let cos = cosine_similarity(&emb, &emb_ref);
    eprintln!("{name}: max |diff| {diff:.2e} (norm {norm:.1}), cosine {cos:.7}");
    assert!(
        diff < 1e-5 * norm.max(1.0) * 10.0,
        "{name}: embedding differs by {diff}"
    );
    assert!(cos > 0.99999, "{name}: cosine {cos}");
    true
}

#[test]
fn released_and_random_models_match_pytorch() {
    let mut names: Vec<String> = std::fs::read_dir(data_dir())
        .unwrap()
        .filter_map(|e| {
            let e = e.unwrap();
            e.path()
                .join("meta.json")
                .exists()
                .then(|| e.file_name().to_string_lossy().into_owned())
        })
        .collect();
    names.sort();
    assert!(!names.is_empty());
    let checked = names.iter().filter(|n| check_reference(n)).count();
    eprintln!("checked {checked} of {} references", names.len());
}

#[test]
fn resample_matches_torchaudio() {
    let dir = data_dir().join("resample");
    for sr in [8000u32, 22050, 44100, 48000] {
        let x = read_f32(&dir.join(format!("in_{sr}.f32")));
        let y_ref = read_f32(&dir.join(format!("out_{sr}.f32")));
        let y = resample(&x, sr, 16000);
        let diff = max_abs_diff(&y, &y_ref);
        assert!(diff < 1e-4, "{sr} Hz: max |diff| {diff}");
    }
}

#[test]
fn too_short_input_is_an_error() {
    let Some(ckpt) = checkpoint("b0-vox2-lm") else {
        return;
    };
    let model = ReDimNet2::from_pytorch(ckpt, &Device::default()).unwrap();
    let min = model.min_samples();
    assert!(model.embed(&vec![0.1; min - 1]).is_err());
    let emb = model.embed(
        &(0..min)
            .map(|i| (i as f32 * 0.01).sin())
            .collect::<Vec<_>>(),
    );
    assert_eq!(emb.unwrap().len(), 192);
}
