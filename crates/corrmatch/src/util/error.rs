//! Error types for corrmatch.

use thiserror::Error;

/// Result alias for corrmatch operations.
pub type CorrMatchResult<T> = std::result::Result<T, CorrMatchError>;

/// Errors that can occur when running corrmatch operations.
#[non_exhaustive]
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum CorrMatchError {
    /// The provided dimensions are invalid (must be non-zero).
    #[error("invalid dimensions: width={width} height={height}")]
    InvalidDimensions {
        /// Requested width.
        width: usize,
        /// Requested height.
        height: usize,
    },
    /// The provided stride is smaller than the image width.
    #[error("invalid stride: width={width} stride={stride}")]
    InvalidStride {
        /// Image width.
        width: usize,
        /// Requested stride.
        stride: usize,
    },
    /// The backing buffer is too small for the requested view.
    #[error("buffer too small: needed={needed} got={got}")]
    BufferTooSmall {
        /// Elements required by the dimensions.
        needed: usize,
        /// Elements in the buffer.
        got: usize,
    },
    /// The buffer holds more elements than the dimensions call for.
    #[error("buffer too large: needed={needed} got={got}")]
    BufferTooLarge {
        /// Elements required by the dimensions.
        needed: usize,
        /// Elements in the buffer.
        got: usize,
    },
    /// An `f32` image or template contains NaN or infinity.
    #[error("image or template contains a NaN or infinite pixel")]
    NonFinitePixel,
    /// The requested ROI lies outside the image bounds.
    #[error(
        "roi out of bounds: x={x} y={y} width={width} height={height} img_width={img_width} img_height={img_height}"
    )]
    RoiOutOfBounds {
        /// Left column.
        x: usize,
        /// Top row.
        y: usize,
        /// Region width.
        width: usize,
        /// Region height.
        height: usize,
        /// Image width.
        img_width: usize,
        /// Image height.
        img_height: usize,
    },
    /// The template is degenerate and cannot be normalized.
    #[error("degenerate template: {reason}")]
    DegenerateTemplate {
        /// What is wrong with it.
        reason: &'static str,
    },
    /// Image I/O failed.
    #[error("image io error: {reason}")]
    ImageIo {
        /// Message of the underlying error.
        reason: String,
    },
    /// Parallel execution requested but rayon feature is not enabled.
    #[error("parallel execution requested but rayon feature is not enabled")]
    ParallelUnavailable,
    /// Invalid configuration parameter.
    #[error("invalid config: {reason}")]
    InvalidConfig {
        /// Which rule was violated.
        reason: &'static str,
    },
}
