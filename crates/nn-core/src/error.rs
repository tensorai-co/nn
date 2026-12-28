use std::fmt;

use crate::DType;

/// What went wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Shapes do not fit together.
    Shape(String),
    /// An operation does not support this type.
    DType {
        /// The operation
        operation: &'static str,
        /// The type it was given
        dtype: DType,
    },
    /// An index is outside the tensor.
    Index(String),
    /// Tensors are on different devices.
    DeviceMismatch(String),
    /// The device is missing, or support for it was not built.
    NoDevice(String),
    /// No kernel can run this on the device.
    NoKernel(String),
    /// The device has too little free memory.
    OutOfMemory {
        /// Bytes asked for
        bytes: usize,
    },
    /// A GPU driver or library call failed.
    Driver(String),
}

/// A result with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message)
            | Self::Index(message)
            | Self::DeviceMismatch(message)
            | Self::NoDevice(message)
            | Self::NoKernel(message)
            | Self::Driver(message) => f.write_str(message),
            Self::DType { operation, dtype } => {
                write!(f, "`{operation}` does not support {dtype}")
            }
            Self::OutOfMemory { bytes } => {
                write!(f, "out of device memory while allocating {bytes} bytes")
            }
        }
    }
}

impl std::error::Error for Error {}
