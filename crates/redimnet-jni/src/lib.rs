//! JNI bindings for [`redimnet`]: ReDimNet2 speaker embeddings in Android apps (or any JVM).
//!
//! This crate builds `libredimnet_jni.so`; the Java side is the `io.github.rustedbytes.redimnet`
//! package in this crate's `java/` directory (`ReDimNet`, `ReDimNetException`).
//! The functions here are the `native` methods of `ReDimNet` and are not meant to be called
//! from Rust.
//!
//! A loaded model is a [`ReDimNet2`] on the heap; Java holds it as an opaque `long` handle
//! and frees it with `ReDimNet.close()`. Every error and panic becomes a `ReDimNetException`
//! in Java.

use std::fmt::Display;

use jni::errors::ErrorPolicy;
use jni::objects::{JClass, JFloatArray, JShortArray, JString};
use jni::refs::Reference;
use jni::strings::JNIString;
use jni::sys::{jboolean, jint, jlong};
use jni::{Env, EnvUnowned, jni_str};
use redimnet::{Device, ReDimNet2, audio};

/// `ReDimNet.DEVICE_CPU`: Burn's flex backend.
const DEVICE_CPU: jint = 0;
/// `ReDimNet.DEVICE_GPU`: wgpu (Vulkan on Android).
const DEVICE_GPU: jint = 1;

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error(transparent)]
    Jni(#[from] jni::errors::Error),
    #[error(transparent)]
    Model(#[from] redimnet::Error),
    #[error("{0}")]
    Argument(String),
}

type Result<T> = std::result::Result<T, Error>;

/// Throws `io.github.rustedbytes.redimnet.ReDimNetException` for an error or a panic and
/// returns the default value (`0`, `null`) to Java, which never sees it.
struct ThrowReDimNetException;

const EXCEPTION_CLASS: &jni::strings::JNIStr =
    jni_str!("io/github/rustedbytes/redimnet/ReDimNetException");

fn throw(env: &mut Env<'_>, message: &str) {
    if env.exception_check() {
        return; // a Java exception is already pending
    }
    if env
        .throw_new(EXCEPTION_CLASS, JNIString::from(message))
        .is_err()
        && !env.exception_check()
    {
        // The class is missing (e.g. stripped by R8): fall back to a plain RuntimeException.
        let _ = env.throw(message);
    }
}

impl<T: Default, E: Display> ErrorPolicy<T, E> for ThrowReDimNetException {
    type Captures<'unowned_env_local: 'native_method, 'native_method> = ();

    fn on_error<'unowned_env_local: 'native_method, 'native_method>(
        env: &mut Env<'unowned_env_local>,
        _cap: &mut Self::Captures<'unowned_env_local, 'native_method>,
        err: E,
    ) -> jni::errors::Result<T> {
        throw(env, &err.to_string());
        Ok(T::default())
    }

    fn on_panic<'unowned_env_local: 'native_method, 'native_method>(
        env: &mut Env<'unowned_env_local>,
        _cap: &mut Self::Captures<'unowned_env_local, 'native_method>,
        payload: Box<dyn std::any::Any + Send + 'static>,
    ) -> jni::errors::Result<T> {
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("unknown panic");
        throw(env, &format!("panic in redimnet: {message}"));
        Ok(T::default())
    }
}

/// Whether this build has the backend for `kind`.
fn has_device(kind: jint) -> bool {
    (kind == DEVICE_CPU && cfg!(feature = "flex")) || (kind == DEVICE_GPU && cfg!(feature = "wgpu"))
}

fn device(kind: jint) -> Result<Device> {
    if !has_device(kind) {
        return Err(Error::Argument(match kind {
            DEVICE_CPU => "this build of libredimnet_jni has no CPU backend".into(),
            DEVICE_GPU => "this build of libredimnet_jni has no GPU backend".into(),
            _ => format!("unknown device {kind}"),
        }));
    }
    #[cfg(feature = "flex")]
    if kind == DEVICE_CPU {
        return Ok(Device::flex());
    }
    #[cfg(feature = "wgpu")]
    if kind == DEVICE_GPU {
        return Ok(Device::wgpu(Default::default()));
    }
    unreachable!("has_device accepted {kind}")
}

/// Moves `model` to the heap and returns its address as the Java handle.
#[allow(unsafe_code, reason = "handle passed to Java")]
fn into_handle(model: ReDimNet2) -> jlong {
    Box::into_raw(Box::new(model)) as jlong
}

/// The model behind a handle from [`into_handle`].
///
/// The Java wrapper passes only handles it got from `nativeLoad` and has not yet freed, and
/// serialises `close()` against the other calls, so the pointer is live for the whole call.
#[allow(unsafe_code, reason = "handle passed to Java")]
fn from_handle<'a>(handle: jlong) -> Result<&'a ReDimNet2> {
    let ptr = handle as *const ReDimNet2;
    if ptr.is_null() {
        return Err(Error::Argument("the model is closed".into()));
    }
    // SAFETY: see above; the pointer came from `Box::into_raw` and is not freed yet.
    Ok(unsafe { &*ptr })
}

/// Resamples to the model's rate (`sample_rate <= 0`: already at it) and embeds.
fn embed(model: &ReDimNet2, samples: Vec<f32>, sample_rate: jint) -> Result<Vec<f32>> {
    let target = model.sample_rate() as u32;
    let samples = if sample_rate > 0 && sample_rate as u32 != target {
        audio::resample(&samples, sample_rate as u32, target)
    } else {
        samples
    };
    Ok(model.embed(&samples)?)
}

fn to_java<'local>(env: &mut Env<'local>, values: &[f32]) -> Result<JFloatArray<'local>> {
    let array = env.new_float_array(values.len())?;
    array.set_region(env, 0, values)?;
    Ok(array)
}

/// `long nativeLoad(String checkpoint, int device)`: loads a ReDimNet2 `.pt` checkpoint.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeLoad<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    checkpoint: JString<'local>,
    device_kind: jint,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong> {
            if checkpoint.is_null() {
                return Err(Error::Argument("the checkpoint path is null".into()));
            }
            let path = checkpoint.try_to_string(env)?;
            let model = ReDimNet2::from_pytorch(&path, &device(device_kind)?)?;
            Ok(into_handle(model))
        })
        .resolve::<ThrowReDimNetException>()
}

/// `void nativeFree(long handle)`: frees a handle from `nativeLoad`; `0` is ignored.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeFree<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    unowned_env
        .with_env(|_env| -> Result<()> {
            let ptr = handle as *mut ReDimNet2;
            if !ptr.is_null() {
                // SAFETY: the Java wrapper frees each handle from `nativeLoad` exactly once,
                // after every other call on it has returned.
                drop(unsafe { Box::from_raw(ptr) });
            }
            Ok(())
        })
        .resolve::<ThrowReDimNetException>()
}

/// `float[] nativeEmbedFloat(long handle, float[] samples, int sampleRate)`: mono samples in
/// `[-1, 1]` at `sampleRate` Hz (resampled to 16 kHz). Returns the speaker embedding.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeEmbedFloat<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    samples: JFloatArray<'local>,
    sample_rate: jint,
) -> JFloatArray<'local> {
    unowned_env
        .with_env(|env| -> Result<JFloatArray<'local>> {
            let model = from_handle(handle)?;
            if samples.is_null() {
                return Err(Error::Argument("samples is null".into()));
            }
            let mut buf = vec![0.0f32; samples.len(env)?];
            samples.get_region(env, 0, &mut buf)?;
            let emb = embed(model, buf, sample_rate)?;
            to_java(env, &emb)
        })
        .resolve::<ThrowReDimNetException>()
}

/// `float[] nativeEmbedPcm16(long handle, short[] samples, int sampleRate)`: mono signed
/// 16-bit PCM, as `AudioRecord` delivers it with `ENCODING_PCM_16BIT`.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeEmbedPcm16<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    samples: JShortArray<'local>,
    sample_rate: jint,
) -> JFloatArray<'local> {
    unowned_env
        .with_env(|env| -> Result<JFloatArray<'local>> {
            let model = from_handle(handle)?;
            if samples.is_null() {
                return Err(Error::Argument("samples is null".into()));
            }
            let mut pcm = vec![0i16; samples.len(env)?];
            samples.get_region(env, 0, &mut pcm)?;
            let buf: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32768.0).collect();
            let emb = embed(model, buf, sample_rate)?;
            to_java(env, &emb)
        })
        .resolve::<ThrowReDimNetException>()
}

/// `int nativeEmbedDim(long handle)`: size of the embeddings.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeEmbedDim<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jint {
    unowned_env
        .with_env(|_env| -> Result<jint> { Ok(from_handle(handle)?.embed_dim() as jint) })
        .resolve::<ThrowReDimNetException>()
}

/// `int nativeMinSamples(long handle)`: shortest input at 16 kHz.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeMinSamples<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jint {
    unowned_env
        .with_env(|_env| -> Result<jint> { Ok(from_handle(handle)?.min_samples() as jint) })
        .resolve::<ThrowReDimNetException>()
}

/// `boolean nativeHasDevice(int device)`: whether this build has the backend.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_redimnet_ReDimNet_nativeHasDevice<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    device_kind: jint,
) -> jboolean {
    has_device(device_kind)
}
