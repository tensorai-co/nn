//! Checks the inputs, packs them where the backend needs it, and allocates
//! the output.

mod attention;
mod joined;
mod linear;
mod math;
mod norm;
mod recurrent;
mod select;

pub use attention::{AttentionOptions, attention, rope, rope_frequencies, rope_interleaved};
pub use joined::{
    NewHeads, add_gated, add_rms_norm, gated_delta_rates, gated_rms_norm, store_heads,
    top_k_softmax,
};
pub use linear::{grouped_linear, linear, matmul};
pub use math::{
    SwigluOptions, add, affine, clamp, div, exp, gelu, gelu_tanh, glu, masked_fill, max, mean, mul,
    relu, sigmoid, silu, softplus, sqrt, sub, sum, swiglu, swiglu_with, tanh, weighted_sum, xielu,
};
pub use norm::{layer_norm, rms_norm, round_nvfp4, round_rows, softmax};
pub use recurrent::{
    causal_conv1d, causal_conv1d_silu, gated_delta, selective_scan, selective_scan_each,
};
pub use select::{argmax, argsort, cat, embedding, gather, top_k};

use nn_core::{DType, Error, Result};

use crate::Tensor;

pub(crate) fn shape_error<T>(message: String) -> Result<T> {
    Err(Error::Shape(message))
}

pub(crate) fn check_float(operation: &'static str, x: &Tensor) -> Result<()> {
    if x.dtype().is_float() {
        return Ok(());
    }
    Err(Error::DType {
        operation,
        dtype: x.dtype(),
    })
}

pub(crate) fn check_dtype(operation: &'static str, x: &Tensor, dtype: DType) -> Result<()> {
    if x.dtype() == dtype {
        return Ok(());
    }
    Err(Error::DType {
        operation,
        dtype: x.dtype(),
    })
}

/// The size of the last dimension, which must not be 0.
pub(crate) fn last(operation: &str, x: &Tensor) -> Result<usize> {
    match x.shape().last() {
        Some(&size) if size > 0 => Ok(size),
        _ => shape_error(format!("`{operation}` cannot use shape {:?}", x.shape())),
    }
}

pub(crate) fn four(x: &Tensor) -> Result<[usize; 4]> {
    x.shape().try_into().or_else(|_| {
        shape_error(format!(
            "expected [batch, heads, length, head_dim], got {:?}",
            x.shape()
        ))
    })
}

/// `shape` with another last dimension.
pub(crate) fn with_last(shape: &[usize], size: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    if let Some(last) = shape.last_mut() {
        *last = size;
    }
    shape
}

/// A new tensor like `x`, for results.
fn like(x: &Tensor) -> Result<Tensor> {
    Tensor::uninitialized(x.shape().into(), x.dtype(), x.device())
}

/// The shape that both expand to. `expand` reports what does not fit.
fn joint_shape(a: &Tensor, b: &Tensor) -> Vec<usize> {
    let dims = a.shape().len().max(b.shape().len());
    let size = |x: &Tensor, i: usize| {
        (i + x.shape().len())
            .checked_sub(dims)
            .map_or(1, |i| x.shape()[i])
    };
    (0..dims)
        .map(|i| match (size(a, i), size(b, i)) {
            (1, size) => size,
            (size, _) => size,
        })
        .collect()
}
