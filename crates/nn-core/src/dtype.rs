use std::fmt;

/// The type of each value in a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    /// 32-bit float
    F32,
    /// 16-bit IEEE float
    F16,
    /// 16-bit float with the range of `F32`
    BF16,
    /// 32-bit signed integer
    I32,
    /// `true` or `false`, stored as one byte
    Bool,
    /// 8-bit unsigned integer
    U8,
    /// 8-bit signed integer
    I8,
    /// 64-bit signed integer
    I64,
    /// 8-bit float with 4 exponent bits and no infinity. The largest value is
    /// 448, and larger ones become NaN. Operations take it only as the codes or
    /// scales of a quantized weight.
    F8E4M3,
}

impl DType {
    /// Bytes per value.
    pub fn size(self) -> usize {
        match self {
            Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 => 1,
        }
    }

    /// Whether this is a float type that all operations can use.
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

mod private {
    pub trait Sealed {}
}

/// A Rust type that matches a [`DType`].
pub trait Element: private::Sealed + Copy + Send + Sync + 'static {
    /// The matching type.
    const DTYPE: DType;
    /// The bytes of `values`.
    fn to_bytes(values: &[Self]) -> Vec<u8>;
    /// Values from bytes. The length must be a multiple of the value size.
    fn from_bytes(bytes: &[u8]) -> Vec<Self>;
}

macro_rules! element {
    ($type:ty, $dtype:ident) => {
        impl private::Sealed for $type {}
        impl Element for $type {
            const DTYPE: DType = DType::$dtype;
            fn to_bytes(values: &[Self]) -> Vec<u8> {
                bytemuck::cast_slice(values).to_vec()
            }
            fn from_bytes(bytes: &[u8]) -> Vec<Self> {
                bytemuck::allocation::pod_collect_to_vec(bytes)
            }
        }
    };
}

element!(f32, F32);
element!(half::f16, F16);
element!(half::bf16, BF16);
element!(i32, I32);
element!(u8, U8);
element!(i8, I8);
element!(i64, I64);

impl private::Sealed for bool {}
impl Element for bool {
    const DTYPE: DType = DType::Bool;
    fn to_bytes(values: &[Self]) -> Vec<u8> {
        values.iter().map(|&v| v.into()).collect()
    }
    fn from_bytes(bytes: &[u8]) -> Vec<Self> {
        bytes.iter().map(|&b| b != 0).collect()
    }
}
