package io.github.rustedbytes.redimnet;

/** An error from the native ReDimNet2 library: a missing file, too-short audio, a closed model. */
public class ReDimNetException extends RuntimeException {
    /** An exception with {@code message}. */
    public ReDimNetException(String message) {
        super(message);
    }
}
