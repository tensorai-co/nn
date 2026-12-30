//! Pairs and chains of small operations that many models have. On a GPU, one call is
//! faster than several if there is little to do.

use nn_core::{DType, Heads, Joined, Result};

use super::{check_dtype, check_float, last, like, shape_error, with_last};
use crate::{RmsNorm, Tensor, add, exp, mul, rope, sigmoid, softmax, softplus, swiglu, top_k};

/// Whether the backend did it at once. If not, it has not done anything.
fn joined(x: &Tensor, operation: Joined<'_>) -> Result<bool> {
    x.device().backend().joined(operation)
}

fn check_like(name: &'static str, x: &Tensor, other: &Tensor) -> Result<()> {
    check_dtype(name, other, x.dtype())?;
    x.check_device(other)?;
    if x.shape() == other.shape() {
        return Ok(());
    }
    shape_error(format!(
        "`{name}` got {:?} and {:?}",
        x.shape(),
        other.shape()
    ))
}

/// [`add`], and the [`rms_norm`] of the sum. This is what a layer of most models starts
/// with. Both have the same shape.
pub fn add_rms_norm(a: &Tensor, b: &Tensor, norm: &RmsNorm) -> Result<(Tensor, Tensor)> {
    const NAME: &str = "add_rms_norm";
    check_float(NAME, a)?;
    check_like(NAME, a, b)?;
    let (weight, eps) = norm.parts(last(NAME, a)?)?;
    a.check_device(weight)?;
    let (a, b, weight) = (a.contiguous()?, b.contiguous()?, weight.contiguous()?);
    if !a.is_empty() {
        let (sum, out) = (like(&a)?, like(&a)?);
        let operation = Joined::AddNormalize {
            a: a.view(),
            b: b.view(),
            weight: weight.view(),
            eps,
            sum: sum.view(),
            out: out.view(),
        };
        if joined(&a, operation)? {
            return Ok((sum, out));
        }
    }
    let sum = add(&a, &b)?;
    let out = norm.forward(&sum)?;
    Ok((sum, out))
}

/// The [`rms_norm`] of `x`, multiplied with `silu(gate)`. Both have the same shape.
pub fn gated_rms_norm(gate: &Tensor, x: &Tensor, norm: &RmsNorm) -> Result<Tensor> {
    const NAME: &str = "gated_rms_norm";
    check_float(NAME, x)?;
    check_like(NAME, x, gate)?;
    let (weight, eps) = norm.parts(last(NAME, x)?)?;
    x.check_device(weight)?;
    let is_packed = [x, gate].iter().all(|x| x.strides().last() == Some(&1));
    if is_packed && !x.is_empty() {
        let (weight, out) = (weight.contiguous()?, like(x)?);
        let operation = Joined::GatedNormalize {
            x: x.view(),
            gate: gate.view(),
            weight: weight.view(),
            eps,
            out: out.view(),
        };
        if joined(x, operation)? {
            return Ok(out);
        }
    }
    swiglu(gate, &norm.forward(x)?)
}

/// `x + y * sigmoid(gate)`, with one gate for each row.
///
/// `x` and `y` have the same shape. The last dimension of `gate` is 1, and the others are
/// the same.
pub fn add_gated(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    const NAME: &str = "add_gated";
    check_float(NAME, x)?;
    check_like(NAME, x, y)?;
    check_dtype(NAME, gate, x.dtype())?;
    x.check_device(gate)?;
    if last(NAME, gate)? != 1 || with_last(x.shape(), 1) != gate.shape() {
        return shape_error(format!("gate is {:?} for {:?}", gate.shape(), x.shape()));
    }
    let (x, y, gate) = (x.contiguous()?, y.contiguous()?, gate.contiguous()?);
    if !x.is_empty() {
        let out = like(&x)?;
        let operation = Joined::AddGated {
            x: x.view(),
            y: y.view(),
            gate: gate.view(),
            out: out.view(),
        };
        if joined(&x, operation)? {
            return Ok(out);
        }
    }
    add(&x, &mul(&y, &sigmoid(&gate)?)?)
}

/// The `decay` and the `rate` for [`gated_delta`](crate::gated_delta), from what a layer
/// gives for each head.
///
/// `rate` is `sigmoid(learn)`, and `decay` is `exp(softplus(forget + bias) * scale)`.
/// `learn` and `forget` are `[length, heads]`. `bias` and `scale` are `F32` and `[heads]`,
/// and `scale` is below 0. The results are `F32`.
pub fn gated_delta_rates(
    learn: &Tensor,
    forget: &Tensor,
    bias: &Tensor,
    scale: &Tensor,
) -> Result<(Tensor, Tensor)> {
    const NAME: &str = "gated_delta_rates";
    check_float(NAME, learn)?;
    check_like(NAME, learn, forget)?;
    let &[_, heads] = learn.shape() else {
        return shape_error(format!("learn is {:?}", learn.shape()));
    };
    for x in [bias, scale] {
        check_dtype(NAME, x, DType::F32)?;
        learn.check_device(x)?;
        if x.shape() != [heads] {
            return shape_error(format!("got {:?} for {heads} heads", x.shape()));
        }
    }
    let is_packed = [learn, forget].iter().all(|x| x.strides()[1] == 1);
    if is_packed && !learn.is_empty() {
        let (bias, scale) = (bias.contiguous()?, scale.contiguous()?);
        let new = || Tensor::uninitialized(learn.shape().into(), DType::F32, learn.device());
        let (decay, rate) = (new()?, new()?);
        let operation = Joined::Rates {
            learn: learn.view(),
            forget: forget.view(),
            bias: bias.view(),
            scale: scale.view(),
            decay: decay.view(),
            rate: rate.view(),
        };
        if joined(learn, operation)? {
            return Ok((decay, rate));
        }
    }
    let forget = softplus(&add(&forget.cast(DType::F32)?, bias)?)?;
    let decay = exp(&mul(&forget, scale)?)?;
    Ok((decay, sigmoid(&learn.cast(DType::F32)?)?))
}

/// The [`softmax`](crate::softmax) of the `count` largest values in the last dimension as
/// `F32`, and their `I32` positions, as from [`top_k`]. This is how most models choose
/// experts.
pub fn top_k_softmax(x: &Tensor, count: usize) -> Result<(Tensor, Tensor)> {
    const NAME: &str = "top_k_softmax";
    check_float(NAME, x)?;
    let size = last(NAME, x)?;
    if (1..=size).contains(&count) && !x.is_empty() {
        let x = x.contiguous()?;
        let new = |dtype| Tensor::uninitialized(with_last(x.shape(), count), dtype, x.device());
        let (shares, positions) = (new(DType::F32)?, new(DType::I32)?);
        let operation = Joined::TopShares {
            x: x.view(),
            shares: shares.view(),
            positions: positions.view(),
        };
        if joined(&x, operation)? {
            return Ok((shares, positions));
        }
    }
    let (best, positions) = top_k(x, count)?;
    Ok((softmax(&best.cast(DType::F32)?)?, positions))
}

/// What [`store_heads`] needs.
#[derive(Debug, Clone, Copy)]
pub struct NewHeads<'a> {
    /// `[1, heads, length, head_dim]`
    pub query: &'a Tensor,
    /// `[1, key_heads, length, head_dim]`
    pub key: &'a Tensor,
    /// `[1, key_heads, length, head_dim]`
    pub value: &'a Tensor,
    /// For queries and keys, before they are turned
    pub norms: Option<(&'a RmsNorm, &'a RmsNorm)>,
    /// As in [`rope`], one for each new row
    pub positions: &'a Tensor,
    /// As in [`rope`]
    pub frequencies: &'a Tensor,
    /// Where each new row goes in the cache
    pub slots: &'a Tensor,
}

/// Gets new rows ready for [`attention`](crate::attention) with a cache, and returns the
/// queries.
///
/// Queries and keys get an [`rms_norm`], if there is one, and a [`rope`]. Then
/// [`Tensor::index_copy`] puts keys and values into the cache, where both are `[1,
/// key_heads, positions, head_dim]`.
pub fn store_heads(new: NewHeads<'_>, keys: &Tensor, values: &Tensor) -> Result<Tensor> {
    if let Some(query) = store_at_once(&new, keys, values)? {
        return Ok(query);
    }
    let turn = |x: &Tensor, norm: Option<&RmsNorm>| match norm {
        Some(norm) => rope(&norm.forward(x)?, new.positions, new.frequencies),
        None => rope(x, new.positions, new.frequencies),
    };
    let query = turn(new.query, new.norms.map(|norms| norms.0))?;
    keys.index_copy(
        2,
        new.slots,
        &turn(new.key, new.norms.map(|norms| norms.1))?,
    )?;
    values.index_copy(2, new.slots, new.value)?;
    Ok(query)
}

/// Nothing, if a backend cannot do it or if anything is unusual. Then the single steps
/// find out what is wrong.
fn store_at_once(new: &NewHeads<'_>, keys: &Tensor, values: &Tensor) -> Result<Option<Tensor>> {
    let NewHeads {
        query, key, value, ..
    } = *new;
    let (&[1, _, length, dim], &[1, key_heads, _, _], &[1, _, room, _]) =
        (query.shape(), key.shape(), keys.shape())
    else {
        return Ok(None);
    };
    let (positions, slots) = (new.positions.contiguous()?, new.slots.contiguous()?);
    let frequencies = new.frequencies.contiguous()?;
    let mut weights = None;
    let mut eps = [0.0; 2];
    if let Some((query, key)) = new.norms {
        let (query, key) = (query.parts(dim)?, key.parts(dim)?);
        eps = [query.1, key.1];
        weights = Some([query.0.contiguous()?, key.0.contiguous()?]);
    }
    let cache = [1, key_heads, room, dim];
    let fits = key.shape() == [1, key_heads, length, dim]
        && value.shape() == key.shape()
        && [keys, values].iter().all(|x| x.shape() == cache)
        && [&positions, &slots]
            .iter()
            .all(|x| x.shape() == [length] && x.dtype() == DType::I32)
        && matches!(*frequencies.shape(), [pairs] if (1..=dim / 2).contains(&pairs))
        && frequencies.dtype() == DType::F32
        && [query, key, value].iter().all(|x| x.strides()[3] == 1)
        && [keys, values]
            .iter()
            .all(|x| x.view().layout.is_contiguous())
        && [key, value, keys, values]
            .iter()
            .all(|x| x.dtype() == query.dtype())
        && weights
            .iter()
            .all(|[query, key]| query.dtype() == key.dtype());
    let is_apart = |x: &&Tensor| !x.shares_memory(keys) && !x.shares_memory(values);
    let fits = fits && [query, key, value].iter().all(is_apart) && !keys.shares_memory(values);
    if !fits || query.is_empty() || key.is_empty() {
        return Ok(None);
    }
    let others = [key, value, keys, values, &positions, &slots, &frequencies];
    for other in others.into_iter().chain(weights.iter().flatten()) {
        query.check_device(other)?;
    }
    let out = like(query)?;
    let done = joined(
        query,
        Joined::StoreHeads(Heads {
            query: query.view(),
            key: key.view(),
            value: value.view(),
            weights: weights.as_ref().map(|all| all.each_ref().map(Tensor::view)),
            eps,
            positions: positions.view(),
            frequencies: frequencies.view(),
            slots: slots.view(),
            out: out.view(),
            keys: keys.view(),
            values: values.view(),
        }),
    )?;
    Ok(done.then_some(out))
}
