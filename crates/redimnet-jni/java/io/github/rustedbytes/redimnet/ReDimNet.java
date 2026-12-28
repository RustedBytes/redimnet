package io.github.rustedbytes.redimnet;

/**
 * ReDimNet2 speaker embeddings, backed by the native library {@code libredimnet_jni.so}.
 *
 * <pre>{@code
 * try (ReDimNet model = ReDimNet.load(new File(getFilesDir(), "b0-vox2-lm.pt").getPath())) {
 *     float[] enrolled = model.embed(enrollmentPcm16, 16000);
 *     float[] probe = model.embed(probePcm16, 16000);
 *     boolean same = ReDimNet.similarity(enrolled, probe) > threshold;
 * }
 * }</pre>
 *
 * <p>Input is mono audio, as {@code float} samples in {@code [-1, 1]} or as 16-bit PCM
 * ({@code AudioRecord} with {@code ENCODING_PCM_16BIT}), at any sample rate: other rates than
 * 16 kHz are resampled. A few seconds of speech give reliable embeddings.
 *
 * <p>Loading and embedding can take a while on a phone: call them off the main thread. Calls
 * on one instance run one at a time; {@link #close()} waits for a running call.
 */
public final class ReDimNet implements AutoCloseable {
    /** Burn's CPU backend (multithreaded). */
    public static final int DEVICE_CPU = 0;
    /** GPU through wgpu (Vulkan); only in builds with the {@code wgpu} feature. */
    public static final int DEVICE_GPU = 1;

    /** Sample rate the model runs at, in Hz. */
    public static final int SAMPLE_RATE = 16000;

    static {
        System.loadLibrary("redimnet_jni");
    }

    private long handle;
    private final int embedDim;
    private final int minSamples;

    private ReDimNet(long handle) {
        this.handle = handle;
        this.embedDim = nativeEmbedDim(handle);
        this.minSamples = nativeMinSamples(handle);
    }

    /** Loads a checkpoint (e.g. {@code b0-vox2-lm.pt}) on the CPU. */
    public static ReDimNet load(String checkpointPath) {
        return load(checkpointPath, DEVICE_CPU);
    }

    /**
     * Loads a checkpoint.
     *
     * @param checkpointPath path of a ReDimNet2 {@code .pt} checkpoint (a file, not an APK
     *                       asset: copy assets to {@code getFilesDir()} first)
     * @param device         {@link #DEVICE_CPU} or {@link #DEVICE_GPU}
     * @throws ReDimNetException if the file cannot be read or the device is not built in
     */
    public static ReDimNet load(String checkpointPath, int device) {
        return new ReDimNet(nativeLoad(checkpointPath, device));
    }

    /** Whether this build of the native library has {@code device}. */
    public static boolean hasDevice(int device) {
        return nativeHasDevice(device);
    }

    /** Size of the embeddings (192 for the released models). */
    public int embedDim() {
        return embedDim;
    }

    /** The shortest input at 16 kHz, in samples. */
    public int minSamples() {
        return minSamples;
    }

    /** Speaker embedding of 16 kHz float samples in {@code [-1, 1]}. */
    public float[] embed(float[] samples) {
        return embed(samples, SAMPLE_RATE);
    }

    /** Speaker embedding of float samples in {@code [-1, 1]} at {@code sampleRate} Hz. */
    public synchronized float[] embed(float[] samples, int sampleRate) {
        return nativeEmbedFloat(live(), samples, sampleRate);
    }

    /** Speaker embedding of 16 kHz 16-bit PCM. */
    public float[] embed(short[] samples) {
        return embed(samples, SAMPLE_RATE);
    }

    /** Speaker embedding of 16-bit PCM at {@code sampleRate} Hz. */
    public synchronized float[] embed(short[] samples, int sampleRate) {
        return nativeEmbedPcm16(live(), samples, sampleRate);
    }

    /**
     * Cosine similarity of two embeddings, in {@code [-1, 1]}: higher means more likely the
     * same speaker. Choose the decision threshold on your own data.
     */
    public static float similarity(float[] a, float[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    "embeddings of different sizes: " + a.length + " and " + b.length);
        }
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        return (float) (dot / Math.max(Math.sqrt(na) * Math.sqrt(nb), 1e-12));
    }

    /** Frees the native model. Further calls throw {@link ReDimNetException}. */
    @Override
    public synchronized void close() {
        long h = handle;
        handle = 0;
        nativeFree(h);
    }

    private long live() {
        if (handle == 0) {
            throw new ReDimNetException("the model is closed");
        }
        return handle;
    }

    private static native long nativeLoad(String checkpoint, int device);

    private static native void nativeFree(long handle);

    private static native float[] nativeEmbedFloat(long handle, float[] samples, int sampleRate);

    private static native float[] nativeEmbedPcm16(long handle, short[] samples, int sampleRate);

    private static native int nativeEmbedDim(long handle);

    private static native int nativeMinSamples(long handle);

    private static native boolean nativeHasDevice(int device);
}
