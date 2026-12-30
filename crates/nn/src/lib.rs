#![doc = include_str!("../../../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]

mod device;
mod layers;
mod ops;
mod pages;
mod quantized;
mod tensor;

pub use device::{Device, Memory, kernels};
pub use layers::{Embedding, LayerNorm, Linear, RmsNorm};
pub use nn_core::{DType, DeviceKind, Element, Error, Format, KernelInfo, KernelPolicy, Result};
pub use ops::{
    AttentionOptions, SwigluOptions, add, affine, argmax, argsort, attention, cat, causal_conv1d,
    clamp, div, embedding, exp, gated_delta, gather, gelu, gelu_tanh, grouped_linear, layer_norm,
    linear, masked_fill, matmul, max, mean, mul, relu, rms_norm, rope, rope_frequencies,
    rope_interleaved, selective_scan, sigmoid, silu, softmax, softplus, sub, sum, swiglu,
    swiglu_with, tanh, top_k, weighted_sum,
};
pub use pages::{Pages, Sequence};
pub use quantized::{Quantized, Weight};
pub use tensor::{Reading, Tensor};
