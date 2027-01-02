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

    /// Whether both are the same memory.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Buffer")
    }
}

/// Bytes on their way from a device.
pub trait Reading: Send {
    /// Whether they are here. This does not wait.
    fn is_done(&self) -> Result<bool>;
    /// Waits for the bytes, and for the work that was queued before them.
    fn wait(&self) -> Result<Vec<u8>>;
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

/// An operation on one tensor, value by value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Unary {
    /// `x * sigmoid(x)`
    Silu,
    /// `1 / (1 + exp(-x))`
    Sigmoid,
    /// `max(x, 0)`
    Relu,
    /// The hyperbolic tangent
    Tanh,
    /// `e` to the power of `x`
    Exp,
    /// The square root
    Sqrt,
    /// `ln(1 + exp(x))`
    Softplus,
    /// `x` times the normal distribution up to `x`
    Gelu,
    /// `Gelu`, approximated with `tanh`
    GeluTanh,
    /// `positive * x * x + x / 2` above 0, and `negative * (exp(x) - 1 - x) + x / 2` below
    Xielu {
        /// How much the result bends above 0
        positive: f32,
        /// How much the result bends below 0
        negative: f32,
    },
    /// The nearest value from `min` to `max`
    Clamp {
        /// The smallest result
        min: f32,
        /// The largest result
        max: f32,
    },
    /// `x * scale + offset`
    Affine {
        /// Multiplies first
        scale: f32,
        /// Added after that
        offset: f32,
    },
}

/// Turns many values into one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reduce {
    /// The sum
    Sum,
    /// The sum divided by the count
    Mean,
    /// The largest value, skipping NaN
    Max,
}

/// How to normalize a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Norm {
    /// `x / sqrt(mean(x * x) + eps)`
    Rms,
    /// The same, after subtracting the mean
    Layer,
}

/// An operation on two tensors, value by value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Binary {
    /// `a + b`
    Add,
    /// `a - b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b`
    Div,
    /// `a * sigmoid(b)`
    Glu,
    /// `a * sigmoid(alpha * a) * (b + beta)`, after limiting `a` to at most `limit`,
    /// and `b` to the range from `-limit` to `limit`
    Swiglu {
        /// See above
        alpha: f32,
        /// See above
        beta: f32,
        /// See above
        limit: f32,
    },
}

/// How the codes of a quantized weight are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// 8-bit floats, as in `DType::F8E4M3`
    F8E4M3,
    /// Signed bytes
    I8,
    /// Unsigned bytes
    U8,
    /// Signed 4-bit integers, two in each byte, the lower half first
    I4,
    /// Unsigned 4-bit integers, packed in the same way
    U4,
    /// 4-bit floats packed in the same way: 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and
    /// the same below 0. MXFP4 and NVFP4 weights use them.
    F4E2M1,
}

impl Format {
    /// Bits for each code.
    pub fn bits(self) -> usize {
        match self {
            Self::F8E4M3 | Self::I8 | Self::U8 => 8,
            _ => 4,
        }
    }
}

/// Turns codes into values: `(code - zero) * scale * multiplier`.
#[derive(Debug, Clone, Copy)]
pub struct Quantization<'a> {
    /// What the codes are
    pub format: Format,
    /// How many rows and columns share a scale. The columns are a multiple of
    /// 8, or as many as the weight has.
    pub block: [usize; 2],
    /// `F32`, `F16`, `BF16` or `F8E4M3`. The shape is that of the weight, with
    /// the last two dimensions divided by `block` and rounded up.
    pub scales: View<'a>,
    /// `I8`, `U8`, `F32`, `F16` or `BF16`, shaped like `scales`
    pub zeros: Option<View<'a>>,
    /// One more factor for the whole weight
    pub multiplier: f32,
    /// The order of the codes and scales. 0 is the usual one, and others are what
    /// [`Backend::prepare`] returned.
    pub order: u32,
}

/// A weight of [`Backend::linear`] or [`Backend::grouped_linear`].
#[derive(Debug, Clone, Copy)]
pub struct Weight<'a> {
    /// The values, or the codes if there is a quantization. Two 4-bit codes
    /// count as one value here.
    pub values: View<'a>,
    /// How to read the codes
    pub quantization: Option<Quantization<'a>>,
}

/// Where the keys of several sequences are in one shared cache.
#[derive(Debug, Clone, Copy)]
pub struct Pages<'a> {
    /// Keys in each page
    pub page_length: usize,
    /// `I32`, `[sequences, most pages]`: the pages of each sequence in order.
    /// Page `p` holds the keys from `p * page_length` on.
    pub table: View<'a>,
    /// `I32`, `[sequences, 12]`: the first query row of each sequence, how many
    /// query rows it has, how many keys it has, and the slot of its state. Then
    /// its first tile if the rows of each sequence are split into tiles of 2, 4,
    /// and so on up to 128. The last one is not 0 if all of its query rows see all of its
    /// keys, even with `causal`.
    pub sequences: View<'a>,
    /// How many tiles of 1, 2, 4, and so on up to 128 rows there are
    pub tiles: [usize; 8],
    /// The most keys that a sequence has
    pub longest: usize,
}

/// Inputs of [`Backend::attention`].
#[derive(Debug, Clone, Copy)]
pub struct Attention<'a> {
    /// `[batch, heads, length, head_dim]`, packed
    pub query: View<'a>,
    /// `[batch, key_heads, key_length, head_dim]`. Only the last dimension is
    /// packed, because this may be part of a cache.
    pub key: View<'a>,
    /// `[batch, key_heads, key_length, value_dim]`, like `key`
    pub value: View<'a>,
    /// `Bool`, viewed as `[batch, heads, length, key_length]`. The first two
    /// strides may be 0. The last two dimensions are packed.
    pub mask: Option<View<'a>>,
    /// `[batch, heads, length]` with any strides: one more score for each
    /// query row. It takes part in the softmax, but has no value to add.
    pub sink: Option<View<'a>>,
    /// Whether a position may only see itself and earlier ones
    pub causal: bool,
    /// Whether that is so even for sequences in `pages` that see ahead
    pub only_past: bool,
    /// How many of the last keys a position may see, itself included. Only if
    /// `causal`.
    pub window: Option<usize>,
    /// Multiplies the scores before the softmax
    pub scale: f32,
    /// After that, each score becomes `limit * tanh(score / limit)`. Not that of the sink
    pub limit: Option<f32>,
    /// `[batch, heads, length, distances]`, packed: what to add after that to the score of the
    /// last key a position may see, the one before it, and so on. Only if `causal`.
    pub bias: Option<View<'a>>,
    /// `Bool`, `[length, blocks]`, packed: which blocks of this many keys each row of a query
    /// sees, counted from the first key of its sequence. It sees all keys after the last block.
    pub chosen: Option<(View<'a>, usize)>,
    /// With pages, `batch` is 1, `length` counts the query rows of all
    /// sequences, and `key_length` is the size of the cache. There is no mask.
    pub pages: Option<Pages<'a>>,
}

/// How a state takes in a new value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// It moves towards the value, for queries and keys of length 1.
    GatedDelta,
    /// It adds the value.
    SelectiveScan,
    /// It adds the value, and each row of a table fades at its own speed. Then `decay` has
    /// these speeds, as `[heads, key_dim]`, and `value_dim` and `key_heads` are 1.
    SelectiveScanEach,
}

/// Inputs of [`Backend::linear_attention`]. Only the last dimension of the first three
/// is packed.
#[derive(Debug, Clone, Copy)]
pub struct LinearAttention<'a> {
    /// How the state changes
    pub rule: Rule,
    /// `[length, key_heads, key_dim]`
    pub query: View<'a>,
    /// `[length, key_heads, key_dim]`
    pub key: View<'a>,
    /// `[length, heads, value_dim]`
    pub value: View<'a>,
    /// `F32`, `[length, heads]`. For [`Rule::GatedDelta`], it can also have a number for
    /// each value of a key: `[length, heads, key_dim]`.
    pub decay: View<'a>,
    /// `F32`, `[length, heads]`
    pub rate: View<'a>,
    /// `F32` or `F16`, `[slots, heads, key_dim, value_dim]`. This is changed.
    pub state: View<'a>,
    /// Which rows belong to which sequence. The pages are not used.
    pub pages: Pages<'a>,
}

/// Several operations that a backend may do at once, for [`Backend::joined`].
///
/// Only the last dimension is packed where it says so. All types are that of `x`, but
/// weights may have another float type.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
#[allow(missing_docs)] // The fields are explained together.
pub enum Joined<'a> {
    /// `sum = a + b`, and `out` is `sum` after [`Norm::Rms`] with a weight. All have the
    /// same shape.
    AddNormalize {
        a: View<'a>,
        b: View<'a>,
        weight: View<'a>,
        eps: f32,
        sum: View<'a>,
        out: View<'a>,
    },
    /// `x` after [`Norm::Rms`] with a weight, times `silu(gate)`. The last dimensions of
    /// `x` and `gate` are packed.
    GatedNormalize {
        x: View<'a>,
        gate: View<'a>,
        weight: View<'a>,
        eps: f32,
        out: View<'a>,
    },
    /// `x + y * sigmoid(gate)`, with one gate for each row
    AddGated {
        x: View<'a>,
        y: View<'a>,
        gate: View<'a>,
        out: View<'a>,
    },
    /// `rate = sigmoid(learn)` and `decay = exp(softplus(forget + bias) * scale)`.
    /// `learn` and `forget` are `[length, heads]` with packed rows. `bias` and `scale`
    /// are `[heads]` and, like the results, `F32`.
    Rates {
        learn: View<'a>,
        forget: View<'a>,
        bias: View<'a>,
        scale: View<'a>,
        decay: View<'a>,
        rate: View<'a>,
    },
    /// [`Backend::top_k`], and the softmax of these values as `F32`
    TopShares {
        x: View<'a>,
        shares: View<'a>,
        positions: View<'a>,
    },
    /// See [`Heads`]
    StoreHeads(Heads<'a>),
}

/// New queries, keys and values. Queries and keys are normalized if there are weights,
/// and turned as in [`Backend::rope`], where pairs are not neighbors.
/// Then keys and values are copied to their slots in the cache.
#[derive(Debug, Clone, Copy)]
pub struct Heads<'a> {
    /// `[1, heads, length, head_dim]`, with a packed last dimension
    pub query: View<'a>,
    /// The same with `key_heads`
    pub key: View<'a>,
    /// The same with `key_heads`
    pub value: View<'a>,
    /// For queries and keys, with one value for each in the last dimension
    pub weights: Option<[View<'a>; 2]>,
    /// The small numbers of these norms
    pub eps: [f32; 2],
    /// `I32`, `[length]`
    pub positions: View<'a>,
    /// `F32`, with one value for each pair
    pub frequencies: View<'a>,
    /// `I32`, `[length]`
    pub slots: View<'a>,
    /// The queries
    pub out: View<'a>,
    /// `[1, key_heads, positions, head_dim]`. This is changed.
    pub keys: View<'a>,
    /// `[1, key_heads, positions, head_dim]`. This is changed.
    pub values: View<'a>,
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
    /// Copies bytes to the start of `buffer`, after all queued work. It is done
    /// with `bytes` when it returns, but the copy itself may come later.
    fn write(&self, buffer: &Buffer, bytes: &[u8]) -> Result<()>;
    /// Sets the first `bytes` bytes to 0.
    fn zero(&self, buffer: &Buffer, bytes: usize) -> Result<()>;
    /// Copies bytes out, starting `offset` bytes in.
    fn read(&self, buffer: &Buffer, offset: usize, bytes: &mut [u8]) -> Result<()>;
    /// Queues copying `bytes` bytes out, starting `offset` bytes in.
    fn start_read(&self, buffer: &Buffer, offset: usize, bytes: usize) -> Result<Box<dyn Reading>>;
    /// Free and total memory in bytes, if this device has its own.
    fn memory(&self) -> Result<Option<(usize, usize)>>;
    /// Gives memory back that was kept to use it again.
    fn release_memory(&self) -> Result<()> {
        Ok(())
    }
    /// Waits for all queued work.
    fn synchronize(&self) -> Result<()>;
    /// Queues a copy of bytes to the start of `to`, which is on another device. Returns `false`
    /// if these devices cannot do it, and nothing was copied. Then the bytes go through main
    /// memory.
    fn copy_to_device(
        &self,
        _from: &Buffer,
        _offset: usize,
        _bytes: usize,
        _to: &Buffer,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Rounds each row to whole steps of 1/127 of its largest absolute value, which is at
    /// least 1e-5. The rows are packed.
    fn round_rows(&self, x: View<'_>, out: View<'_>) -> Result<()>;

    /// Rounds each 16 values next to each other to `F4E2M1`, with one scale in `F8E4M3`: a
    /// sixth of their largest absolute value, which is at least 1/512 and at most 448. Both
    /// sides are packed, and have a multiple of 16 values.
    fn round_nvfp4(&self, x: View<'_>, out: View<'_>) -> Result<()>;

    /// Copies and converts. Both sides may have any strides, but they do not
    /// share memory.
    fn copy(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// Copies `x` into `out`, where position `i` of dimension `dim` goes to
    /// position `indices[i]`. `indices` is `I32`. Both sides may have any
    /// strides and have the same type.
    fn index_copy(&self, x: View<'_>, dim: usize, indices: View<'_>, out: View<'_>) -> Result<()>;
    /// `a` and `b` have the shape of `out` and may have any strides.
    fn binary(&self, operation: Binary, a: View<'_>, b: View<'_>, out: View<'_>) -> Result<()>;
    /// Changes each value on its own.
    fn unary(&self, operation: Unary, x: View<'_>, out: View<'_>) -> Result<()>;
    /// `x` may have any strides. `out` has its shape without `dim`.
    fn reduce(&self, operation: Reduce, x: View<'_>, dim: usize, out: View<'_>) -> Result<()>;
    /// `x` is `[count, each, dim]`, `weights` is `F32` and `[count, each]`, and `out` is
    /// `[count, dim]`: the sum of `each` rows of `x` times their weights.
    fn weighted_sum(&self, x: View<'_>, weights: View<'_>, out: View<'_>) -> Result<()>;
    /// Puts `value` where the `Bool` `mask` is true. `x` and `mask` have the
    /// shape of `out` and may have any strides.
    fn masked_fill(&self, x: View<'_>, mask: View<'_>, value: f32, out: View<'_>) -> Result<()>;
    /// Over the last dimension.
    fn softmax(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// Over the last dimension, then `* weight + bias`. The other dimensions of `x`
    /// may have any strides. `weight` and `bias` have the same float type, which may
    /// differ from that of `x`. A bias comes only with a weight.
    fn normalize(
        &self,
        norm: Norm,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
        out: View<'_>,
    ) -> Result<()>;
    /// Rows of `weight` picked by the `I32` `ids`.
    fn embedding(&self, ids: View<'_>, weight: View<'_>, out: View<'_>) -> Result<()>;
    /// Values picked along the last dimension by the `I32` `indices`. All
    /// other dimensions match.
    fn gather(&self, x: View<'_>, indices: View<'_>, out: View<'_>) -> Result<()>;
    /// Copies the codes and scales of a quantized weight in the order that the
    /// backend reads fastest. The sizes stay the same. Returns a number for this
    /// order, which only means something to this backend. It is 0, and nothing is
    /// copied, if the usual order is the best one for this weight.
    fn prepare(&self, weight: Weight<'_>, codes: View<'_>, scales: View<'_>) -> Result<u32> {
        let _ = (weight, codes, scales);
        Ok(0)
    }
    /// The values of a quantized weight.
    fn dequantize(&self, weight: Weight<'_>, out: View<'_>) -> Result<()>;
    /// `x` is `[.., in]`, `weight` is `[out, in]` and `bias` is `[out]`. All
    /// have the same type, unless the weight is quantized.
    fn linear(
        &self,
        policy: KernelPolicy,
        x: View<'_>,
        weight: Weight<'_>,
        bias: Option<View<'_>>,
        out: View<'_>,
    ) -> Result<()>;
    /// Row `i` of `out` is row `i / each` of `x`, times the transpose of
    /// `weight[groups[i]]`, plus `bias[groups[i]]`.
    ///
    /// `x` is `[count, in]`, `weight` is `[number of groups, out, in]`, `bias` is
    /// `[number of groups, out]`, and `groups` is `I32` and has `count * each` values.
    fn grouped_linear(
        &self,
        policy: KernelPolicy,
        x: View<'_>,
        weight: Weight<'_>,
        bias: Option<View<'_>>,
        groups: View<'_>,
        out: View<'_>,
    ) -> Result<()>;
    /// `x` is `[batch, heads, length, head_dim]`. Only its last dimension is
    /// packed. `positions` is `I32` and `[1 or batch, length]`. `frequencies` is `F32` and
    /// `[directions, pairs]`. Values after the last pair stay the same.
    ///
    /// With more than one direction, `positions` is `[directions, length]`, and the angle is
    /// the sum over all of them.
    ///
    /// Pairs are neighbors if `interleaved`. Otherwise the first half of the
    /// rotated values pairs with the second half.
    fn rope(
        &self,
        x: View<'_>,
        positions: View<'_>,
        frequencies: View<'_>,
        interleaved: bool,
        out: View<'_>,
    ) -> Result<()>;
    /// `out` is `[batch, heads, length, value_dim]`.
    fn attention(&self, policy: KernelPolicy, inputs: Attention<'_>, out: View<'_>) -> Result<()>;
    /// `x` is `[length, channels]`, `weight` is `[size, channels]` with the oldest
    /// position first, and `state` is `[slots, size - 1, channels]`. It has the
    /// last rows of each sequence and is changed. All have the same type. Only the
    /// last dimension of `x` is packed. With `silu`, that is applied to the result.
    fn causal_conv1d(
        &self,
        x: View<'_>,
        weight: View<'_>,
        state: View<'_>,
        pages: Pages<'_>,
        silu: bool,
        out: View<'_>,
    ) -> Result<()>;
    /// `out` is `[length, heads, value_dim]`.
    fn linear_attention(
        &self,
        policy: KernelPolicy,
        inputs: LinearAttention<'_>,
        out: View<'_>,
    ) -> Result<()>;
    /// `I32` positions of the largest values in the last dimension. The first
    /// one wins a tie.
    fn argmax(&self, x: View<'_>, out: View<'_>) -> Result<()>;
    /// The largest values in the last dimension and their `I32` positions,
    /// largest first. The first one wins a tie.
    fn top_k(&self, x: View<'_>, values: View<'_>, indices: View<'_>) -> Result<()>;

    /// Whether `argsort` finds the `count` largest of `size` values faster than
    /// `top_k`, for this many rows.
    fn prefers_sort(&self, rows: usize, size: usize, count: usize) -> bool {
        let _ = (rows, size, count);
        false
    }
    /// The `I32` positions that sort the last dimension. Equal values keep
    /// their order, and NaN comes last. `x` holds floats or `I32`.
    fn argsort(&self, x: View<'_>, descending: bool, out: View<'_>) -> Result<()>;

    /// Does several operations at once, and returns whether it did. If not, `nn` does one
    /// after the other.
    fn joined(&self, operation: Joined<'_>) -> Result<bool> {
        let _ = operation;
        Ok(false)
    }
}
