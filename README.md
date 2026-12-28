# redimnet-burn

[![crates.io](https://img.shields.io/crates/v/redimnet-burn.svg)](https://crates.io/crates/redimnet-burn)
[![docs.rs](https://img.shields.io/docsrs/redimnet-burn)](https://docs.rs/redimnet-burn)
[![license](https://img.shields.io/crates/l/redimnet-burn.svg)](LICENSE)

[ReDimNet2](https://github.com/PalabraAI/redimnet2) speaker embeddings in pure Rust, on
[Burn](https://burn.dev) `0.23.0-pre.4`, for inference.

The released PyTorch checkpoints load as they are: the model configuration (`model_config`)
and the weights (`state_dict`) are both read from the `.pt` file, with no conversion step and
no Python.

| Model | Params | Vox1-O EER (`lm`) | Rust vs PyTorch (max abs diff of embedding) |
|:---|:---:|:---:|:---:|
| b0 | 1.1M | 1.04 % | 1.5e-5 |
| b1 | 2.1M | 0.78 % | 4.6e-5 |
| b2 | 3.6M | 0.57 % | 1.7e-5 |
| b3 | 4.1M | 0.42 % | 1.5e-5 |
| b4 | 6.6M | 0.37 % | 1.6e-5 |
| b5 | 8.9M | 0.33 % | 1.3e-5 |
| b6 | 12.3M | 0.29 % | 1.4e-5 |

All 20 released checkpoints (`vox2`, `vb2+vox2_v0`, `vb2+vox2+cnc2_v0`; `ptn` and `lm`) give
the reference embeddings with a cosine similarity of 1.0000000 (embedding norms are 14 to 133).

## Usage

```sh
cargo add redimnet-burn
```

The library is imported as `redimnet`. It re-exports `burn` and `Device`, so you do not need
to depend on the Burn pre-release yourself.

```rust
use redimnet::{Device, ReDimNet2, audio, cosine_similarity};

fn main() -> redimnet::Result<()> {
    let model = ReDimNet2::from_pytorch("b6-vox2-lm.pt", &Device::default())?;

    // Any sample rate: resampled to 16 kHz like torchaudio.functional.resample.
    let a = audio::read_wav_at("a.wav", 16_000)?;
    let b = audio::read_wav_at("b.wav", 16_000)?;
    let score = cosine_similarity(&model.embed(&a)?, &model.embed(&b)?);
    println!("same-speaker score: {score:.3}");
    Ok(())
}
```

`ReDimNet2::forward` takes a `[batch, samples]` tensor of equal-length waveforms and returns
`[batch, embed_dim]`. Embeddings are not normalised, as in the reference; score them with
cosine similarity.

Checkpoints: `redimnet::pretrained_url("b6", "vox2", "lm")` gives the release URL, or see the
[model zoo](https://github.com/PalabraAI/redimnet2#model-zoo).

### Command line

From a checkout of the repository:

```sh
curl -LO https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vox2-lm.pt
cargo run --release --example embed -- --model b6-vox2-lm.pt a.wav b.wav c.wav
```

prints the pairwise cosine similarities (`--output emb.jsonl` saves the embeddings).

## Backends

| Feature | Backend |
|:---|:---|
| `flex` (default) | Pure-Rust CPU, SIMD and multithreaded |
| `apple-amx` | `flex` with matrix products on the Apple AMX coprocessor (M1-M3) |
| `wgpu` | Vulkan / Metal / DirectX 12 |
| `metal` | Apple GPUs |
| `cuda` | NVIDIA GPUs |
| `fusion` | GPU kernel fusion |
| `autotune` | GPU kernel autotuning (see below) |

Pass a `Device` (`Device::flex()`, `Device::cuda(0)`, `Device::wgpu(..)`) to `from_pytorch`.
`wav` (default) enables `audio::read_wav`.

`wgpu` was checked on an RTX 3090 (Vulkan): the embeddings match the CPU ones to 1.3e-5.
`cuda` does not build with the crates.io release of Burn `0.23.0-pre.4`: `cubecl-llvm`
turns on llvm-sys's `disable-alltargets-init` while `pliron-llvm` needs those functions.
Until the next Burn pre-release, use `wgpu` on NVIDIA GPUs, or patch Burn to its git `main`.

With `autotune`, b6 on the RTX 3090 drops from 340 ms to 65 ms for a 7.3 s utterance, but
the first call of each process spends about 45 s tuning and each new input length a few
seconds more (the tuning is not kept between runs). Turn it on for long-running services
that see the same input lengths again and again, not for one-shot use.

On a 12-core CPU, a 7.3 s utterance takes 86 ms with b0 and 690 ms with b6 on `flex`,
about the same as PyTorch on the CPU (72 ms and 710 ms).

## What is implemented

The `ReDimNet2Wrap` forward pass for inference:

- the TF-style log-mel front end (`feat_type: tf`): waveform normalisation, pre-emphasis,
  windowed DFT, mel filterbank, log, mean removal; the DFT and mel matrices are read from
  the checkpoint;
- the backbone: stem, stages with strided 2D convolutions, `basic_resnet` 2D blocks
  (including fractional `conv_exp`), 1D time-context blocks (`conv+att`, `att`, `conv`,
  `fc`), softmax-weighted aggregation of earlier feature maps, `agg_gnorm`, `dual_agg`,
  1D/2D outputs with or without a head;
- ASTP pooling with or without global context, BatchNorm and the embedding layer
  (`emb_bn`, `pad_right_samples`, `before_pool_offset` too).

At load time, BatchNorms that follow a linear operation are folded into it and the
aggregation weights are softmaxed once. Options no released model uses and that the crate
does not implement (`feat_type: pt`, `causal`, ConvNeXt 2D blocks, `v2_`/`sdwm_` 1D
blocks, RoPE attention) are refused with `Error::Unsupported` when the checkpoint is
loaded.

## Tests

The tests are in the repository, not in the published crate. `tests/data` holds the outputs of the reference implementation (`python/`, a git submodule
of the upstream repository: clone with `--recursive` or run `git submodule update --init`) on a test signal: features and embedding for every released checkpoint and for
six random-weight models that cover the options no release uses. The checkpoints themselves
are not in the repository:

```sh
mkdir -p weights/pt && cd weights/pt
for m in b0 b1 b2 b3 b4 b5 b6; do for t in ptn lm; do
  curl -sLO "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/$m-vox2-$t.pt"
done; done
cd ../.. && cargo test --release
```

A model test whose checkpoint is missing is skipped; `scripts/make_random_references.sh`
recreates the random-weight checkpoints. To regenerate the references (Python
with `torch`, `torchaudio`, `scipy`, `soundfile`):

```sh
python scripts/make_reference.py weights/pt/b0-vox2-lm.pt tests/data/b0-vox2-lm
scripts/make_random_references.sh          # PYTHON=... to pick the interpreter
python scripts/make_resample_reference.py tests/data/resample
cargo run --release --example compare -- weights/pt/b0-vox2-lm.pt tests/data/b0-vox2-lm
```

## License

MIT, like the [reference implementation](https://github.com/PalabraAI/redimnet2); see
[LICENSE](LICENSE). Cite the paper if you use the models:
[ReDimNet2: Scaling Speaker Verification via Time-Pooled Dimension Reshaping](https://arxiv.org/abs/2603.11841).
