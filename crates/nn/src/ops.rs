use nn_core::{Attention, Binary, DType, Error, Result};

use crate::{Device, Tensor};

fn shape_error<T>(message: String) -> Result<T> {
    Err(Error::Shape(message))
}

fn check_float(operation: &'static str, x: &Tensor) -> Result<()> {
    if x.dtype().is_float() {
        return Ok(());
    }
    Err(Error::DType {
        operation,
        dtype: x.dtype(),
    })
}

fn check_dtype(operation: &'static str, x: &Tensor, dtype: DType) -> Result<()> {
    if x.dtype() == dtype {
        return Ok(());
    }
    Err(Error::DType {
        operation,
        dtype: x.dtype(),
    })
}

/// The size of the last dimension, which must not be 0.
fn last(operation: &str, x: &Tensor) -> Result<usize> {
    match x.shape().last() {
        Some(&size) if size > 0 => Ok(size),
        _ => shape_error(format!("`{operation}` cannot use shape {:?}", x.shape())),
    }
}

fn four(x: &Tensor) -> Result<[usize; 4]> {
    x.shape().try_into().or_else(|_| {
        shape_error(format!(
            "expected [batch, heads, length, head_dim], got {:?}",
            x.shape()
        ))
    })
}

/// `shape` with another last dimension.
fn with_last(shape: &[usize], size: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    if let Some(last) = shape.last_mut() {
        *last = size;
    }
    shape
}

fn binary(operation: Binary, name: &'static str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    check_float(name, a)?;
    check_dtype(name, b, a.dtype())?;
    a.check_device(b)?;
    let dims = a.shape().len().max(b.shape().len());
    let size = |x: &Tensor, i: usize| {
        (i + x.shape().len())
            .checked_sub(dims)
            .map_or(1, |i| x.shape()[i])
    };
    let shape: Vec<usize> = (0..dims)
        .map(|i| match (size(a, i), size(b, i)) {
            (1, size) => size,
            (size, _) => size,
        })
        .collect();
    let (a, b) = (a.expand(&shape)?, b.expand(&shape)?);
    let out = Tensor::uninitialized(shape, a.dtype(), a.device())?;
    if !out.is_empty() {
        a.device()
            .backend()
            .binary(operation, a.view(), b.view(), out.view())?;
    }
    Ok(out)
}

/// `a + b`. Dimensions of size 1 are repeated to match.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(Binary::Add, "add", a, b)
}

/// `a * b`, value by value. Dimensions of size 1 are repeated to match.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(Binary::Mul, "mul", a, b)
}

/// The SwiGLU activation: `silu(gate) * x`.
pub fn swiglu(gate: &Tensor, x: &Tensor) -> Result<Tensor> {
    binary(Binary::Swiglu, "swiglu", gate, x)
}

/// The SiLU activation, also called Swish: `x * sigmoid(x)`.
#[doc(alias = "swish")]
pub fn silu(x: &Tensor) -> Result<Tensor> {
    check_float("silu", x)?;
    let x = x.contiguous()?;
    let out = Tensor::uninitialized(x.shape().into(), x.dtype(), x.device())?;
    if !x.is_empty() {
        x.device().backend().silu(x.view(), out.view())?;
    }
    Ok(out)
}

/// Turns the last dimension into probabilities that add up to 1.
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    check_float("softmax", x)?;
    last("softmax", x)?;
    let x = x.contiguous()?;
    let out = Tensor::uninitialized(x.shape().into(), x.dtype(), x.device())?;
    if !x.is_empty() {
        x.device().backend().softmax(x.view(), out.view())?;
    }
    Ok(out)
}

/// Root mean square normalization over the last dimension.
///
/// Computes `x / sqrt(mean(x * x) + eps) * weight`.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    check_float("rms_norm", x)?;
    check_float("rms_norm", weight)?;
    x.check_device(weight)?;
    let dim = last("rms_norm", x)?;
    if weight.shape() != [dim] {
        return shape_error(format!("weight is {:?}, expected [{dim}]", weight.shape()));
    }
    let (x, weight) = (x.contiguous()?, weight.contiguous()?);
    let out = Tensor::uninitialized(x.shape().into(), x.dtype(), x.device())?;
    if !x.is_empty() {
        x.device()
            .backend()
            .rms_norm(x.view(), weight.view(), eps, out.view())?;
    }
    Ok(out)
}

/// Picks rows of `weight`, which is `[count, dim]`.
///
/// `ids` is `I32` and has any shape. The result has one more dimension.
///
/// On the CPU, an id outside the table is an error. GPUs cannot report that,
/// so they return a row of NaN instead.
pub fn embedding(ids: &Tensor, weight: &Tensor) -> Result<Tensor> {
    check_dtype("embedding", ids, DType::I32)?;
    check_float("embedding", weight)?;
    ids.check_device(weight)?;
    let &[_, dim] = weight.shape() else {
        return shape_error(format!(
            "weight is {:?}, expected [count, dim]",
            weight.shape()
        ));
    };
    let (ids, weight) = (ids.contiguous()?, weight.contiguous()?);
    let shape = [ids.shape(), &[dim]].concat();
    let out = Tensor::uninitialized(shape, weight.dtype(), ids.device())?;
    if !out.is_empty() {
        ids.device()
            .backend()
            .embedding(ids.view(), weight.view(), out.view())?;
    }
    Ok(out)
}

/// Picks values along the last dimension.
///
/// `indices` is `I32` and matches `x` in every other dimension. An index
/// outside `x` is handled as in [`embedding`].
pub fn gather(x: &Tensor, indices: &Tensor) -> Result<Tensor> {
    check_float("gather", x)?;
    check_dtype("gather", indices, DType::I32)?;
    x.check_device(indices)?;
    let count = last("gather", indices)?;
    last("gather", x)?;
    if with_last(x.shape(), count) != indices.shape() {
        return shape_error(format!(
            "indices are {:?}, but x is {:?}",
            indices.shape(),
            x.shape()
        ));
    }
    let (x, indices) = (x.contiguous()?, indices.contiguous()?);
    let out = Tensor::uninitialized(indices.shape().into(), x.dtype(), x.device())?;
    if !out.is_empty() {
        x.device()
            .backend()
            .gather(x.view(), indices.view(), out.view())?;
    }
    Ok(out)
}

/// Multiplies by the transpose of `weight` and adds `bias`.
///
/// `x` is `[.., in]`, `weight` is `[out, in]`, and `bias` is `[out]`. All
/// have the same type. The result is `[.., out]`.
#[doc(alias = "matmul")]
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    check_float("linear", x)?;
    check_dtype("linear", weight, x.dtype())?;
    x.check_device(weight)?;
    let dim = last("linear", x)?;
    let rows = match weight.shape() {
        &[rows, size] if size == dim => rows,
        shape => return shape_error(format!("weight is {shape:?}, expected [out, {dim}]")),
    };
    if let Some(bias) = bias {
        check_dtype("linear", bias, x.dtype())?;
        x.check_device(bias)?;
        if bias.shape() != [rows] {
            return shape_error(format!("bias is {:?}, expected [{rows}]", bias.shape()));
        }
    }
    let (x, weight) = (x.contiguous()?, weight.contiguous()?);
    let bias = bias.map(Tensor::contiguous).transpose()?;
    let out = Tensor::uninitialized(with_last(x.shape(), rows), x.dtype(), x.device())?;
    if !out.is_empty() {
        x.device().backend().linear(
            x.device().policy(),
            x.view(),
            weight.view(),
            bias.as_ref().map(Tensor::view),
            out.view(),
        )?;
    }
    Ok(out)
}

/// The usual rotation speeds for [`rope`]: `base` to the power of
/// `-2i / head_dim`.
pub fn rope_frequencies(head_dim: usize, base: f32, device: &Device) -> Result<Tensor> {
    let values: Vec<f32> = (0..head_dim / 2)
        .map(|i| (f64::from(base).powf(-2.0 * i as f64 / head_dim as f64)) as f32)
        .collect();
    Tensor::from_slice(&values, [head_dim / 2], device)
}

/// Rotary position embedding.
///
/// `x` is `[batch, heads, length, head_dim]`. `positions` is `I32`, and
/// either `[length]` or `[batch, length]`. `frequencies` is `F32` with
/// `head_dim / 2` values, as from [`rope_frequencies`].
///
/// Value `i` is rotated together with value `i + head_dim / 2`. This is the
/// order that Hugging Face models use.
#[doc(alias = "rotary_embedding")]
pub fn rope(x: &Tensor, positions: &Tensor, frequencies: &Tensor) -> Result<Tensor> {
    check_float("rope", x)?;
    check_dtype("rope", positions, DType::I32)?;
    check_dtype("rope", frequencies, DType::F32)?;
    x.check_device(positions)?;
    x.check_device(frequencies)?;
    let [batch, _, length, dim] = four(x)?;
    let positions = match positions.shape() {
        &[size] if size == length => positions.contiguous()?.reshape([1, length])?,
        &[b, size] if (b == 1 || b == batch) && size == length => positions.contiguous()?,
        shape => {
            return shape_error(format!(
                "positions are {shape:?}, expected [{length}] or [{batch}, {length}]"
            ));
        }
    };
    if dim % 2 != 0 || frequencies.shape() != [dim / 2] {
        return shape_error(format!(
            "frequencies are {:?}, but head_dim is {dim}",
            frequencies.shape()
        ));
    }
    let (x, frequencies) = (x.contiguous()?, frequencies.contiguous()?);
    let out = Tensor::uninitialized(x.shape().into(), x.dtype(), x.device())?;
    if !x.is_empty() {
        x.device()
            .backend()
            .rope(x.view(), positions.view(), frequencies.view(), out.view())?;
    }
    Ok(out)
}

/// Settings for [`attention`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AttentionOptions {
    /// Whether each position sees only itself and earlier ones
    pub causal: bool,
    /// `Bool`, `true` where a query position may see a key position
    pub mask: Option<Tensor>,
    /// Multiplies the scores; the default is `1 / sqrt(head_dim)`
    pub scale: Option<f32>,
}

impl AttentionOptions {
    /// Every position sees every other one.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`causal`](Self::causal).
    #[must_use]
    pub fn causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    /// Sets [`mask`](Self::mask).
    #[must_use]
    pub fn mask(mut self, mask: Tensor) -> Self {
        self.mask = Some(mask);
        self
    }

    /// Sets [`scale`](Self::scale).
    #[must_use]
    pub fn scale(mut self, scale: f32) -> Self {
        self.scale = Some(scale);
        self
    }
}

/// Scaled dot-product attention.
///
/// `query` is `[batch, heads, length, head_dim]`. `key` and `value` are
/// `[batch, key_heads, key_length, head_dim]`. If there are fewer key heads,
/// each one serves several query heads. This covers grouped-query and
/// multi-query attention, and the keys need not be repeated.
///
/// With `causal`, the query is taken to be the last `length` positions. This
/// makes decoding with a cache work without a mask.
///
/// A mask can be any shape that expands to
/// `[batch, heads, length, key_length]`. A position that may see nothing
/// gives zeros.
#[doc(alias = "scaled_dot_product_attention")]
#[doc(alias = "sdpa")]
pub fn attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: &AttentionOptions,
) -> Result<Tensor> {
    check_float("attention", query)?;
    for x in [key, value] {
        check_dtype("attention", x, query.dtype())?;
        query.check_device(x)?;
    }
    let [batch, heads, length, dim] = four(query)?;
    let [key_batch, key_heads, key_length, key_dim] = four(key)?;
    if key.shape() != value.shape()
        || batch != key_batch
        || dim != key_dim
        || key_heads == 0
        || heads % key_heads != 0
        || key_length == 0
    {
        return shape_error(format!(
            "query is {:?}, key is {:?} and value is {:?}",
            query.shape(),
            key.shape(),
            value.shape()
        ));
    }
    if options.causal && length > key_length {
        return shape_error(format!(
            "causal attention needs at least {length} keys, got {key_length}"
        ));
    }
    let mask = match &options.mask {
        None => None,
        Some(mask) => {
            check_dtype("attention", mask, DType::Bool)?;
            query.check_device(mask)?;
            // Pack the last two dimensions. The first two may repeat.
            let shape = [&[1; 4][mask.shape().len().min(4)..], mask.shape()].concat();
            let mask = mask.reshape(shape)?;
            let [b, h, ..] = four(&mask)?;
            let mask = mask.expand(&[b, h, length, key_length])?.contiguous()?;
            Some(mask.expand(&[batch, heads, length, key_length])?)
        }
    };
    let query = query.contiguous()?;
    // Part of a cache has gaps between the heads. Copying it for every new
    // token would be slow.
    let packed_rows = |x: &Tensor| x.strides()[2..] == [dim, 1];
    let (key, value) = if packed_rows(key) && key.strides() == value.strides() {
        (key.clone(), value.clone())
    } else {
        (key.contiguous()?, value.contiguous()?)
    };
    let out = Tensor::uninitialized(query.shape().into(), query.dtype(), query.device())?;
    if !out.is_empty() {
        let inputs = Attention {
            query: query.view(),
            key: key.view(),
            value: value.view(),
            mask: mask.as_ref().map(Tensor::view),
            causal: options.causal,
            scale: options.scale.unwrap_or_else(|| (dim as f32).sqrt().recip()),
        };
        let device = query.device();
        device
            .backend()
            .attention(device.policy(), inputs, out.view())?;
    }
    Ok(out)
}

/// The position of the largest value in the last dimension, as `I32`.
///
/// The first one wins a tie. The last dimension is removed.
pub fn argmax(x: &Tensor) -> Result<Tensor> {
    check_float("argmax", x)?;
    last("argmax", x)?;
    let x = x.contiguous()?;
    let shape = x.shape()[..x.shape().len() - 1].to_vec();
    let out = Tensor::uninitialized(shape, DType::I32, x.device())?;
    if !x.is_empty() {
        x.device().backend().argmax(x.view(), out.view())?;
    }
    Ok(out)
}

/// The `count` largest values in the last dimension, and their `I32`
/// positions.
///
/// They are sorted, largest first. The first one wins a tie.
pub fn top_k(x: &Tensor, count: usize) -> Result<(Tensor, Tensor)> {
    check_float("top_k", x)?;
    let size = last("top_k", x)?;
    if count == 0 || count > size {
        return shape_error(format!("cannot take the top {count} of {size} values"));
    }
    let x = x.contiguous()?;
    let shape = with_last(x.shape(), count);
    let values = Tensor::uninitialized(shape.clone(), x.dtype(), x.device())?;
    let indices = Tensor::uninitialized(shape, DType::I32, x.device())?;
    if !x.is_empty() {
        x.device()
            .backend()
            .top_k(x.view(), values.view(), indices.view())?;
    }
    Ok((values, indices))
}
