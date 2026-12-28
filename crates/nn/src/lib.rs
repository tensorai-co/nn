#![doc = include_str!("../../../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]

mod device;
mod layers;
mod ops;
mod tensor;

pub use device::{Device, kernels};
pub use layers::{Embedding, Linear, RmsNorm};
pub use nn_core::{DType, DeviceKind, Element, Error, KernelInfo, KernelPolicy, Result};
pub use ops::{
    AttentionOptions, add, argmax, attention, embedding, gather, linear, mul, rms_norm, rope,
    rope_frequencies, silu, softmax, swiglu, top_k,
};
pub use tensor::Tensor;
