//! Errors.

use std::path::PathBuf;

/// The result type of this crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Everything that can go wrong loading a model or computing an embedding.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The checkpoint is malformed or does not match its configuration.
    #[error("checkpoint: {0}")]
    Checkpoint(String),
    /// The configuration is inconsistent.
    #[error("invalid model configuration: {0}")]
    Config(String),
    /// The configuration uses an option this crate does not implement.
    #[error("unsupported model option: {0}")]
    Unsupported(String),
    /// The input is shorter than the model's receptive field.
    #[error("input has {samples} samples, the model needs at least {min}")]
    TooShort {
        /// Samples given.
        samples: usize,
        /// Samples needed.
        min: usize,
    },
    /// The audio file could not be decoded.
    #[error("audio: {0}")]
    Audio(String),
    /// Reading results back from the device failed.
    #[error("backend: {0}")]
    Backend(String),
}
