# redimnet

[ReDimNet2](https://github.com/PalabraAI/redimnet2) speaker embeddings in pure Rust, on
[Burn](https://burn.dev): speaker verification on servers, desktops and phones, from the
released PyTorch checkpoints with no conversion step and no Python.

| Crate | |
|:---|:---|
| [`redimnet`](crates/redimnet) | The library: load a `.pt` checkpoint, embed audio, compare embeddings. CPU, wgpu, Metal and CUDA backends. |
| [`redimnet-jni`](crates/redimnet-jni) | JNI bindings and a Java wrapper for Android apps (or any JVM). |

```rust
use redimnet::{Device, ReDimNet2, audio, cosine_similarity};

let model = ReDimNet2::from_pytorch("b6-vox2-lm.pt", &Device::default())?;
let a = audio::read_wav_at("a.wav", 16_000)?;
let b = audio::read_wav_at("b.wav", 16_000)?;
let score = cosine_similarity(&model.embed(&a)?, &model.embed(&b)?);
```

```java
try (ReDimNet model = ReDimNet.load(checkpointPath)) {
    float score = ReDimNet.similarity(model.embed(pcmA, 16000), model.embed(pcmB, 16000));
}
```

All 20 released checkpoints give the embeddings of the reference implementation to within
5e-5 (cosine similarity 1.0000000). See the crate READMEs for usage, backends and models.

## Development

```sh
git clone --recursive https://github.com/RustedBytes/redimnet   # python/ is a submodule
cd redimnet
```

| Path | |
|:---|:---|
| `crates/redimnet` | The library, its `embed` and `compare` examples and the reference tests |
| `crates/redimnet-jni` | The JNI library (`src/`) and the Java wrapper (`java/`) |
| `python/` | The reference implementation ([PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2)), a git submodule |
| `scripts/` | Reference generation (Python) and the Android build |
| `weights/` | Checkpoints for the tests (not in git) |

### Tests

`crates/redimnet/tests/data` holds the outputs of the reference implementation on a test
signal: features and embedding for every released checkpoint, and for six random-weight
models that cover the options no release uses. The checkpoints are not in git:

```sh
mkdir -p weights/pt && cd weights/pt
for m in b0 b1 b2 b3 b4 b5 b6; do for t in ptn lm; do
  curl -sLO "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/$m-vox2-$t.pt"
done; done
cd ../.. && cargo test --release
```

A model test whose checkpoint is missing is skipped. To regenerate the references (Python
with `torch`, `torchaudio`, `scipy`, `soundfile`):

```sh
D=crates/redimnet/tests/data
python scripts/make_reference.py weights/pt/b0-vox2-lm.pt $D/b0-vox2-lm
scripts/make_random_references.sh          # random-weight checkpoints; PYTHON=... picks the interpreter
python scripts/make_resample_reference.py $D/resample
cargo run --release -p redimnet --example compare -- weights/pt/b0-vox2-lm.pt $D/b0-vox2-lm
```

### Android

```sh
cargo install cargo-ndk
ANDROID_NDK_HOME=/path/to/android-ndk scripts/build-android.sh   # dist/redimnet-jni-android-<version>.zip
```

### Releases

Pushing a `v*` tag runs `.github/workflows/release.yml`: it builds the Android libraries
(`arm64-v8a`, `x86_64`), checks their JNI exports and 16 KB alignment, and attaches
`redimnet-jni-android-<tag>.zip` and its SHA-256 to the GitHub release, which it creates if
needed. Running the workflow by hand gives the archive as a workflow artifact only.

```sh
git tag v0.1.0 && git push origin v0.1.0
```

## License

MIT, like the reference implementation; see [LICENSE](LICENSE). Cite the paper if you use
the models:
[ReDimNet2: Scaling Speaker Verification via Time-Pooled Dimension Reshaping](https://arxiv.org/abs/2603.11841).
