# redimnet-jni

JNI bindings for the [`redimnet`](https://crates.io/crates/redimnet) speaker embedding models
(ReDimNet2 on [Burn](https://burn.dev)): a shared library, `libredimnet_jni.so`, and a small
Java wrapper, for Android apps or any JVM. Use it for speaker verification on the phone:
enroll a voice once, then compare new recordings against it, with no network.

## Get it

Each [GitHub release](https://github.com/RustedBytes/redimnet/releases) has
`redimnet-jni-android-<version>.zip` (and its `.sha256`):

```text
jniLibs/arm64-v8a/libredimnet_jni.so       # phones, 4.5 MB
jniLibs/x86_64/libredimnet_jni.so          # emulator
java/io/github/rustedbytes/redimnet/*.java
```

Copy `jniLibs/` to `app/src/main/jniLibs/` and the `java/` sources to
`app/src/main/java/`. If R8 minifies the app, keep the wrapper:
`-keep class io.github.rustedbytes.redimnet.** { *; }`. The libraries target Android 7.0
(API 24) and later and use 16 KB pages, as Google Play requires for Android 15+ devices.

Or build it yourself with [cargo-ndk](https://github.com/bbqsrc/cargo-ndk) and the Android
NDK, from a checkout of the [repository](https://github.com/RustedBytes/redimnet):

```sh
cargo install cargo-ndk
ANDROID_NDK_HOME=/path/to/android-ndk scripts/build-android.sh   # dist/redimnet-jni-android-<version>.zip
```

| Feature | |
|---|---|
| `flex` (default) | CPU: Burn's pure-Rust backend, multithreaded (`ReDimNet.DEVICE_CPU`) |
| `wgpu` | GPU through wgpu, Vulkan on Android (`ReDimNet.DEVICE_GPU`); 64 MB per ABI, untested on phones |

## Models

The library loads the ReDimNet2 checkpoints released by
[PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2#model-zoo) as they are. The
small ones suit phones:

| Checkpoint | File | Vox1-O EER |
|:---|:---:|:---:|
| [`b0-vox2-lm.pt`](https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b0-vox2-lm.pt) | 5.6 MB | 1.04 % |
| [`b1-vox2-lm.pt`](https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b1-vox2-lm.pt) | 9.8 MB | 0.78 % |
| [`b2-vox2-lm.pt`](https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b2-vox2-lm.pt) | 16 MB | 0.57 % |
| [`b3-vox2-lm.pt`](https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vox2-lm.pt) | 18 MB | 0.42 % |

`ReDimNet.load` needs a file path, not an asset. Download the checkpoint at run time, or ship
it in `assets/` and copy it out once:

```java
File checkpoint = new File(context.getFilesDir(), "b0-vox2-lm.pt");
if (!checkpoint.exists()) {
    try (InputStream in = context.getAssets().open("b0-vox2-lm.pt")) {
        Files.copy(in, checkpoint.toPath());
    }
}
```

## Use

```java
import io.github.rustedbytes.redimnet.ReDimNet;

// Off the main thread: loading and embedding take a while on a phone.
try (ReDimNet model = ReDimNet.load(checkpoint.getPath())) {
    float[] enrolled = model.embed(enrollmentPcm16, 16000);  // short[] from AudioRecord
    float[] probe = model.embed(probePcm16, 16000);
    float score = ReDimNet.similarity(enrolled, probe);      // cosine, in [-1, 1]
    boolean sameSpeaker = score > threshold;
}
```

- Input: mono, as `short[]` (`AudioRecord` with `ENCODING_PCM_16BIT`) or `float[]` in
  `[-1, 1]`, at any sample rate (resampled to 16 kHz). Use a few seconds of speech; the
  shortest accepted input is `minSamples()` at 16 kHz.
- Embeddings are `float[192]`. Store the enrolled ones; average several for a more robust
  voiceprint. Pick the `similarity` threshold on recordings of your own users.
- Errors (missing file, too-short audio, a device not built in, a closed model) throw
  `ReDimNetException`.
- Calls on one instance run one at a time; `close()` frees the native model.

## License

MIT; see [LICENSE](https://github.com/RustedBytes/redimnet/blob/main/LICENSE).
