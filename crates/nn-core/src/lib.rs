//! Shared types and the [`Backend`] trait for `nn`.
//!
//! Most programs should use the `nn` crate instead. This crate is for writing
//! a backend. A backend sees raw memory and shapes. Tensors, shape checks and
//! output allocation live in `nn`.

mod backend;
mod dtype;
mod error;
mod layout;

pub use backend::{
    Attention, Backend, Binary, Buffer, DeviceKind, Format, Heads, Joined, KernelInfo,
    KernelPolicy, LinearAttention, Norm, Pages, Quantization, Reading, Reduce, Rule, Unary, View,
    Weight,
};
pub use dtype::{DType, Element};
pub use error::{Error, Result};
pub use layout::Layout;
