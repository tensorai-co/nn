use std::{any::Any, fmt, sync::Arc};

use crate::{DType, Error, Layout, Result};

/// The kind of device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceKind {
    /// The processor
    Cpu,
    /// An NVIDIA GPU
    Cuda,
}

/// Which kernels a device may use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelPolicy {
    /// The fastest that fits, with fallback.
    #[default]
    Fastest,
    /// Only the portable versions. Useful to check a fast one.
    Portable,
    /// One kernel by name. It is an error if it cannot run. Operations that
    /// have no kernel of this name are not affected.
    Named(&'static str),
}

/// One way to run an operation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct KernelInfo {
    /// The operation, such as `attention`
    pub operation: &'static str,
    /// The kernel, such as `portable`
    pub name: &'static str,
    /// The types it supports
    pub dtypes: &'static [DType],
    /// Whether it can run on this device
    pub available: bool,
}

impl KernelInfo {
    /// Describes a kernel.
    pub fn new(
        operation: &'static str,
        name: &'static str,
        dtypes: &'static [DType],
        available: bool,
    ) -> Self {
        Self {
            operation,
            name,
            dtypes,
            available,
        }
    }
}

/// Device memory. Clones share the same memory.
#[derive(Clone)]
pub struct Buffer(Arc<dyn Any + Send + Sync>);

impl Buffer {
    /// Wraps a backend's own memory type.
    pub fn new(memory: impl Any + Send + Sync) -> Self {
        Self(Arc::new(memory))
    }

    /// The backend's own memory type.
    pub fn downcast<T: Any>(&self) -> Result<&T> {
        self.0
            .downcast_ref()
            .ok_or_else(|| Error::DeviceMismatch("memory belongs to another device".into()))
    }
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Buffer")
    }
}

/// Memory with a type and a layout.
#[derive(Debug, Clone, Copy)]
pub struct View<'a> {
    /// The memory
    pub buffer: &'a Buffer,
    /// The type of each value
    pub dtype: DType,
    /// Where the values are
    pub layout: &'a Layout,
}

impl View<'_> {
    /// Size of each dimension.
    pub fn shape(&self) -> &[usize] {
        &self.layout.shape
    }

    /// Size of the last dimension, or 1 for a single value.
    pub fn last(&self) -> usize {
        self.shape().last().copied().unwrap_or(1)
    }
}

/// An operation on two tensors, value by value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Binary {
    /// `a + b`
    Add,
    /// `a * b`
    Mul,
    /// `silu(a) * b`
    Swiglu,
}

/// Inputs of [`Backend::attention`].
#[derive(Debug, Clone, Copy)]
pub struct Attention<'a> {
    /// `[batch, heads, length, head_dim]`
    pub query: View<'a>,
    /// `[batch, key_heads, key_length, head_dim]`. The last two dimensions are
    /// packed, but there may be gaps between heads, as in part of a cache.
    pub key: View<'a>,
    /// Same shape and strides as `key`
    pub value: View<'a>,
    /// `Bool`, viewed as `[batch, heads, length, key_length]`. The first two
    /// strides may be 0. The last two dimensions are packed.
    pub mask: Option<View<'a>>,
    /// Whether a position may only see itself and earlier ones
    pub causal: bool,
    /// Multiplies the scores before the softmax
    pub scale: f32,
}

/// What a device has to provide.
///
/// `nn` checks every shape and type first. Unless noted, all views are packed
/// and `out` has the same type as `x`. Views never overlap `out`.
pub trait Backend: Send + Sync + fmt::Debug {
    /// The kind of device.
    fn kind(&self) -> DeviceKind;
    /// The device number, from 0.
    fn index(&self) -> usize;
    /// The name people know, such as `NVIDIA L40S`.
    fn name(&self) -> &str;
    /// The build target, such as `sm_89`.
    fn arch(&self) -> &str;
    /// The kernels of operations that have more than one, best first.
    fn kernels(&self) -> Vec<KernelInfo>;

    /// New memory with undefined contents.
    fn allocate(&self, bytes: usize) -> Result<Buffer>;
    /// Copies bytes to the start of `buffer`.
    fn write(&self, buffer: &Buffer, bytes: &[u8]) -> Result<()>;
    /// Copies bytes out, starting `offset` bytes in.
    fn read(&self, buffer: &Buffer, offset: usize, bytes: &mut [u8]) -> Result<()>;
    /// Waits for all queued work.
    fn synchronize(&self) -> Result<()>;

    /// Copies and converts. Both sides may have any strides, but they do not
    /// share memory.
    fn copy(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// `a` and `b` have the shape of `out` and may have any strides.
    fn binary(&self, operation: Binary, a: View<'_>, b: View<'_>, out: View<'_>) -> Result<()>;
    /// `x * sigmoid(x)`
    fn silu(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// Over the last dimension.
    fn softmax(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// Over the last dimension. `weight` may have another float type.
    fn rms_norm(&self, x: View<'_>, weight: View<'_>, eps: f32, out: View<'_>) -> Result<()>;
    /// Rows of `weight` picked by the `I32` `ids`.
    fn embedding(&self, ids: View<'_>, weight: View<'_>, out: View<'_>) -> Result<()>;
    /// Values picked along the last dimension by the `I32` `indices`. All
    /// other dimensions match.
    fn gather(&self, x: View<'_>, indices: View<'_>, out: View<'_>) -> Result<()>;
    /// `x` is `[.., in]`, `weight` is `[out, in]` and `bias` is `[out]`.
    fn linear(
        &self,
        policy: KernelPolicy,
        x: View<'_>,
        weight: View<'_>,
        bias: Option<View<'_>>,
        out: View<'_>,
    ) -> Result<()>;
    /// `x` is `[batch, heads, length, head_dim]`. `positions` is `I32` and
    /// `[1 or batch, length]`. `frequencies` is `F32` and `[head_dim / 2]`.
    fn rope(
        &self,
        x: View<'_>,
        positions: View<'_>,
        frequencies: View<'_>,
        out: View<'_>,
    ) -> Result<()>;
    /// `out` has the shape of the query.
    fn attention(&self, policy: KernelPolicy, inputs: Attention<'_>, out: View<'_>) -> Result<()>;
    /// `I32` positions of the largest values in the last dimension. The first
    /// one wins a tie.
    fn argmax(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// The largest values in the last dimension and their `I32` positions,
    /// largest first. The first one wins a tie.
    fn top_k(&self, x: View<'_>, values: View<'_>, indices: View<'_>) -> Result<()>;
}
