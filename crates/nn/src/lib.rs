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
    AttentionOptions, NewHeads, SwigluOptions, add, add_gated, add_rms_norm, affine, argmax,
    argsort, attention, cat, causal_conv1d, causal_conv1d_silu, clamp, div, embedding, exp,
    gated_delta, gated_delta_rates, gated_rms_norm, gather, gelu, gelu_tanh, glu, grouped_linear,
    layer_norm, linear, masked_fill, matmul, max, mean, mul, relu, rms_norm, rope,
    rope_frequencies, rope_interleaved, round_nvfp4, round_rows, selective_scan,
    selective_scan_each, sigmoid, silu, softmax, softplus, sqrt, store_heads, sub, sum, swiglu,
    swiglu_with, tanh, top_k, top_k_softmax, weighted_sum, xielu,
};
pub use pages::{Pages, Sequence};
pub use quantized::{Quantized, Weight};
pub use tensor::{Reading, Tensor};
