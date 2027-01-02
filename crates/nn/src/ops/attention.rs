use nn_core::{Attention, DType, Result};

use super::{check_dtype, check_float, four, like, shape_error};
use crate::{Device, Pages, Tensor};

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
/// either `[length]` or `[batch, length]`. `frequencies` is `F32`, with one
/// value for each pair of values, as from [`rope_frequencies`].
///
/// With `n` frequencies, value `i` is rotated together with value `i + n`.
/// This is the order that most Hugging Face models use. If `2 * n` is less
/// than `head_dim`, the values after that stay the same.
///
/// Things such as the parts of a picture have a position in each of several directions.
/// Then `positions` is `[directions, length]` and `frequencies` is `[directions, n]`. The
/// angle of a pair is the sum over all directions.
#[doc(alias = "rotary_embedding")]
pub fn rope(x: &Tensor, positions: &Tensor, frequencies: &Tensor) -> Result<Tensor> {
    rotate(x, positions, frequencies, false)
}

/// Like [`rope`], but each value is rotated together with its neighbor: 0 with
/// 1, 2 with 3, and so on.
///
/// Weights that were trained with one order do not work with the other.
pub fn rope_interleaved(x: &Tensor, positions: &Tensor, frequencies: &Tensor) -> Result<Tensor> {
    rotate(x, positions, frequencies, true)
}

fn rotate(
    x: &Tensor,
    positions: &Tensor,
    frequencies: &Tensor,
    interleaved: bool,
) -> Result<Tensor> {
    check_float("rope", x)?;
    check_dtype("rope", positions, DType::I32)?;
    check_dtype("rope", frequencies, DType::F32)?;
    x.check_device(positions)?;
    x.check_device(frequencies)?;
    let [batch, _, length, dim] = four(x)?;
    let frequencies = frequencies.contiguous()?;
    let (directions, pairs) = match *frequencies.shape() {
        [pairs] => (1, pairs),
        [directions, pairs] => (directions, pairs),
        _ => return shape_error(format!("frequencies are {:?}", frequencies.shape())),
    };
    let positions = match positions.shape() {
        shape if frequencies.shape().len() == 2 => {
            if shape != [directions, length] || directions == 0 {
                return shape_error(format!(
                    "positions are {shape:?}, expected [{directions}, {length}]"
                ));
            }
            positions.contiguous()?
        }
        &[size] if size == length => positions.contiguous()?.reshape([1, length])?,
        &[b, size] if (b == 1 || b == batch) && size == length => positions.contiguous()?,
        shape => {
            return shape_error(format!(
                "positions are {shape:?}, expected [{length}] or [{batch}, {length}]"
            ));
        }
    };
    if dim % 2 != 0 || pairs == 0 || 2 * pairs > dim {
        return shape_error(format!(
            "frequencies are {:?}, but head_dim is {dim}",
            frequencies.shape()
        ));
    }
    // Heads usually come out of a transpose, which is fine as it is.
    let x = if x.strides()[3] == 1 {
        x.clone()
    } else {
        x.contiguous()?
    };
    let frequencies = frequencies.reshape([directions, pairs])?;
    let out = like(&x)?;
    if !x.is_empty() {
        x.device().backend().rope(
            x.view(),
            positions.view(),
            frequencies.view(),
            interleaved,
            out.view(),
        )?;
    }
    Ok(out)
}

/// Settings for [`attention`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AttentionOptions {
    /// Whether each position sees only itself and earlier ones
    pub causal: bool,
    /// Whether this is so even for a sequence in [`pages`](Self::pages) that
    /// [sees ahead](crate::Sequence::sees_ahead). Some models look ahead only in a few layers.
    pub only_past: bool,
    /// `Bool`, `true` where a query position may see a key position
    pub mask: Option<Tensor>,
    /// How many of the last positions each one sees, itself included; the
    /// default is all of them. Later ones do not count, if it sees any.
    pub window: Option<usize>,
    /// One more score for each head, for attention that goes nowhere
    pub sink: Option<Tensor>,
    /// Multiplies the scores; the default is `1 / sqrt(head_dim)`
    pub scale: Option<f32>,
    /// Keeps the scores between `-limit` and `limit`, with `limit * tanh(score / limit)`. It
    /// must be above 0.
    pub limit: Option<f32>,
    /// What to add to the score of a key, by how far it is before the query
    pub bias: Option<Tensor>,
    /// Which blocks of keys each query sees, and how many keys are in a block
    pub chosen: Option<(Tensor, usize)>,
    /// Where the keys of each sequence are, if they share one cache
    pub pages: Option<Pages>,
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

    /// Sets [`only_past`](Self::only_past).
    #[must_use]
    pub fn only_past(mut self, only_past: bool) -> Self {
        self.only_past = only_past;
        self
    }

    /// Sets [`mask`](Self::mask).
    #[must_use]
    pub fn mask(mut self, mask: Tensor) -> Self {
        self.mask = Some(mask);
        self
    }

    /// Sets [`window`](Self::window). This needs `causal`.
    #[must_use]
    pub fn window(mut self, window: usize) -> Self {
        self.window = Some(window);
        self
    }

    /// Sets [`sink`](Self::sink).
    ///
    /// It is `[heads]` or `[batch, heads, length]`, and has the type of the
    /// query. The scores take part in the softmax after scaling, but add
    /// nothing to the result.
    #[must_use]
    pub fn sink(mut self, sink: Tensor) -> Self {
        self.sink = Some(sink);
        self
    }

    /// Sets [`pages`](Self::pages).
    #[must_use]
    pub fn pages(mut self, pages: Pages) -> Self {
        self.pages = Some(pages);
        self
    }

    /// Sets [`scale`](Self::scale).
    #[must_use]
    pub fn scale(mut self, scale: f32) -> Self {
        self.scale = Some(scale);
        self
    }

    /// Sets [`limit`](Self::limit).
    #[doc(alias = "softcap")]
    #[must_use]
    pub fn limit(mut self, limit: f32) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Sets [`bias`](Self::bias). This needs `causal`.
    ///
    /// It is `[batch, heads, length, distances]`, and has the type of the query. The first
    /// value of a row is for the key at the position of the query itself, the next one for the
    /// key before it, and so on. Keys that are further away get nothing. It is added after
    /// [`scale`](Self::scale) and [`limit`](Self::limit).
    #[doc(alias = "relative position bias")]
    #[must_use]
    pub fn bias(mut self, bias: Tensor) -> Self {
        self.bias = Some(bias);
        self
    }

    /// Sets [`chosen`](Self::chosen), for models that look for the best places first, and then
    /// see only those.
    ///
    /// It is `Bool` and `[length, blocks]`, and the same for all batches and heads. The first
    /// block has the first `size` keys of a sequence, and so on. Keys after the last block are
    /// always seen. Unlike a [`mask`](Self::mask), this also works with [`pages`](Self::pages),
    /// and it is small.
    #[doc(alias = "sparse attention")]
    #[must_use]
    pub fn chosen(mut self, blocks: Tensor, size: usize) -> Self {
        self.chosen = Some((blocks, size));
        self
    }
}

/// Scaled dot-product attention.
///
/// `query` is `[batch, heads, length, head_dim]`. `key` is
/// `[batch, key_heads, key_length, head_dim]`, and `value` is the same except
/// that its last dimension may have another size. If there are fewer key heads,
/// each one serves several query heads. This covers grouped-query and
/// multi-query attention, and the keys need not be repeated.
///
/// With `causal`, the query is taken to be the last `length` positions. This
/// makes decoding with a cache work without a mask.
///
/// A mask can be any shape that expands to
/// `[batch, heads, length, key_length]`. A position that may see nothing
/// gives zeros.
///
/// [`Pages`] lets sequences of different lengths run together.
#[doc(alias = "scaled_dot_product_attention")]
#[doc(alias = "sdpa")]
pub fn attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: &AttentionOptions,
) -> Result<Tensor> {
    check_float("attention", query)?;
    let others = [options.sink.as_ref(), options.bias.as_ref()];
    for x in [key, value].into_iter().chain(others.into_iter().flatten()) {
        check_dtype("attention", x, query.dtype())?;
        query.check_device(x)?;
    }
    let [batch, heads, length, dim] = four(query)?;
    let [key_batch, key_heads, key_length, key_dim] = four(key)?;
    let [.., value_dim] = four(value)?;
    if key.shape()[..3] != value.shape()[..3]
        || batch != key_batch
        || dim != key_dim
        || key_heads == 0
        || heads % key_heads != 0
        || key_length == 0
        || dim == 0
    {
        return shape_error(format!(
            "query is {:?}, key is {:?} and value is {:?}",
            query.shape(),
            key.shape(),
            value.shape()
        ));
    }
    if let Some(pages) = &options.pages {
        query.check_device(pages.positions())?;
        pages.check(batch, length, key_length)?;
        if options.mask.is_some() {
            return shape_error("attention with pages cannot have a mask".into());
        }
    } else if options.causal && length > key_length {
        return shape_error(format!(
            "causal attention needs at least {length} keys, got {key_length}"
        ));
    }
    if options.window == Some(0) || (options.window.is_some() && !options.causal) {
        return shape_error("a window needs `causal` and at least one position".into());
    }
    if options
        .limit
        .is_some_and(|limit| !(limit > 0.0 && limit.is_finite()))
    {
        return shape_error("the limit of the scores must be above 0".into());
    }
    let bias = match &options.bias {
        None => None,
        Some(bias) => {
            let shape = bias.shape();
            if !options.causal || shape.len() != 4 || shape[..3] != [batch, heads, length] {
                return shape_error(format!(
                    "the bias is {shape:?}, expected [{batch}, {heads}, {length}, distances] \
                     and `causal`"
                ));
            }
            // With no distances there is nothing to add.
            Some(bias.contiguous()?).filter(|bias| !bias.is_empty())
        }
    };
    let chosen = match &options.chosen {
        None => None,
        Some((chosen, size)) => {
            check_dtype("attention", chosen, DType::Bool)?;
            query.check_device(chosen)?;
            if !matches!(*chosen.shape(), [rows, _] if rows == length) || *size == 0 {
                return shape_error(format!(
                    "the chosen blocks of {size} keys are {:?}, expected [{length}, blocks]",
                    chosen.shape()
                ));
            }
            // With no blocks, all keys are seen.
            let chosen = Some(chosen.contiguous()?).filter(|chosen| !chosen.is_empty());
            chosen.map(|chosen| (chosen, *size))
        }
    };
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
    let sink = match &options.sink {
        Some(sink) if sink.shape() == [heads] => Some(
            sink.reshape([1, heads, 1])?
                .expand(&[batch, heads, length])?,
        ),
        Some(sink) if sink.shape() == [batch, heads, length] => Some(sink.clone()),
        Some(sink) => {
            return shape_error(format!(
                "sink is {:?}, expected [{heads}] or [{batch}, {heads}, {length}]",
                sink.shape()
            ));
        }
        None => None,
    };
    let query = query.contiguous()?;
    // Part of a cache has gaps between the heads. Copying it for every new
    // token would be slow.
    let packed_rows = |x: &Tensor| match x.strides()[3] {
        1 => Ok(x.clone()),
        _ => x.contiguous(),
    };
    let (key, value) = (packed_rows(key)?, packed_rows(value)?);
    let shape = vec![batch, heads, length, value_dim];
    let out = Tensor::uninitialized(shape, query.dtype(), query.device())?;
    if !out.is_empty() {
        let inputs = Attention {
            query: query.view(),
            key: key.view(),
            value: value.view(),
            mask: mask.as_ref().map(Tensor::view),
            sink: sink.as_ref().map(Tensor::view),
            causal: options.causal,
            only_past: options.only_past,
            window: options.window,
            scale: options.scale.unwrap_or_else(|| (dim as f32).sqrt().recip()),
            limit: options.limit,
            bias: bias.as_ref().map(Tensor::view),
            chosen: chosen.as_ref().map(|(chosen, size)| (chosen.view(), *size)),
            pages: options.pages.as_ref().map(Pages::view),
        };
        let device = query.device();
        device
            .backend()
            .attention(device.policy(), inputs, out.view())?;
    }
    Ok(out)
}
