use nn_core::{DType, LinearAttention, Result, Rule};

use super::{check_dtype, check_float, like, shape_error};
use crate::{Pages, Tensor};

/// `x`, or a copy where only the values of each row are packed.
fn packed_rows(x: &Tensor) -> Result<Tensor> {
    match x.strides().last() {
        Some(1) => Ok(x.clone()),
        _ => x.contiguous(),
    }
}

/// A state is changed in place, so a copy would not do.
fn check_packed(name: &str, state: &Tensor) -> Result<()> {
    if state.view().layout.is_contiguous() {
        return Ok(());
    }
    shape_error(format!("the state of `{name}` has to be packed"))
}

/// Mixes each position with the few before it, for each channel on its own.
///
/// `x` is `[length, channels]` and has the new positions of all sequences, as
/// described by `pages`. `weight` is `[size, channels]`: one row for each of the
/// last `size` positions, the oldest first. Before the start of a sequence, all
/// values are 0.
///
/// `state` is `[slots, size - 1, channels]`. It keeps the last positions of each
/// sequence for the next call.
#[doc(alias = "depthwise")]
pub fn causal_conv1d(x: &Tensor, weight: &Tensor, state: &Tensor, pages: &Pages) -> Result<Tensor> {
    convolve(x, weight, state, pages, false)
}

/// The same as [`causal_conv1d`], and then [`silu`](crate::silu). Most layers with a
/// convolution have both, and one call is faster than two.
pub fn causal_conv1d_silu(
    x: &Tensor,
    weight: &Tensor,
    state: &Tensor,
    pages: &Pages,
) -> Result<Tensor> {
    convolve(x, weight, state, pages, true)
}

fn convolve(
    x: &Tensor,
    weight: &Tensor,
    state: &Tensor,
    pages: &Pages,
    silu: bool,
) -> Result<Tensor> {
    const NAME: &str = "causal_conv1d";
    check_float(NAME, x)?;
    for other in [weight, state] {
        check_dtype(NAME, other, x.dtype())?;
        x.check_device(other)?;
    }
    x.check_device(pages.positions())?;
    let (&[length, channels], &[size, columns]) = (x.shape(), weight.shape()) else {
        return shape_error(format!(
            "x is {:?} and weight is {:?}, expected [length, channels] and [size, channels]",
            x.shape(),
            weight.shape()
        ));
    };
    let slots = match state.shape() {
        &[slots, kept, wide] if kept + 1 == size && [columns, wide] == [channels; 2] => slots,
        shape => {
            return shape_error(format!(
                "x is {:?}, weight is {:?} and state is {shape:?}",
                x.shape(),
                weight.shape()
            ));
        }
    };
    pages.check_states(length, slots)?;
    check_packed(NAME, state)?;
    let (x, weight) = (packed_rows(x)?, weight.contiguous()?);
    let out = like(&x)?;
    if !out.is_empty() {
        x.device().backend().causal_conv1d(
            x.view(),
            weight.view(),
            state.view(),
            pages.view(),
            silu,
            out.view(),
        )?;
    }
    Ok(out)
}

/// Linear attention with the gated delta rule, which needs a state of a fixed size
/// instead of a growing cache.
///
/// Each head has a table that says which value belongs to a key. For each position,
/// in order:
///
/// 1. The table fades: it is multiplied by `decay`.
/// 2. What it has for `key` moves towards `value`. With a `rate` of 1 it becomes
///    exactly this value, and with 0 nothing changes.
/// 3. The result is what the table has for `query`, divided by `sqrt(key_dim)`.
///
/// Queries and keys are scaled to a length of 1 first.
///
/// `query` and `key` are `[length, key_heads, key_dim]`, and `value` is
/// `[length, heads, value_dim]`. If there are fewer key heads, each one serves
/// several heads. `decay` and `rate` are `F32` and `[length, heads]`. The result has
/// the shape of `value`. The rows are the new positions of all sequences, as
/// described by `pages`.
///
/// `decay` can also be `[length, heads, key_dim]`. Then each part of a key fades at its own
/// speed, as in Kimi Delta Attention.
///
/// `state` has the tables and is changed. It is `[slots, heads, key_dim, value_dim]`, and
/// either `F32` or `F16`. Reading and writing it takes most of the time in calls with few
/// positions, and `F16` is half the size. It rounds the tables after each call.
#[doc(alias = "linear_attention")]
#[doc(alias = "gated_delta_net")]
#[doc(alias = "kimi_delta_attention")]
pub fn gated_delta(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    decay: &Tensor,
    rate: &Tensor,
    state: &Tensor,
    pages: &Pages,
) -> Result<Tensor> {
    let inputs = [query, key, value, decay, rate];
    linear_attention(Rule::GatedDelta, inputs, state, pages)
}

/// Linear attention that adds up what it has seen, as in the state space models of
/// Mamba-2.
///
/// It has the same inputs as [`gated_delta`], with a simpler rule. Each head has a
/// table, and for each position, in order:
///
/// 1. The table fades: it is multiplied by `decay`.
/// 2. `value`, multiplied by `rate`, is added for `key`.
/// 3. The result is what the table has for `query`.
///
/// Nothing is scaled. Papers about state space models call `key` B, `query` C, and
/// `value` x.
#[doc(alias = "mamba2")]
#[doc(alias = "ssm")]
#[doc(alias = "retention")]
pub fn selective_scan(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    decay: &Tensor,
    rate: &Tensor,
    state: &Tensor,
    pages: &Pages,
) -> Result<Tensor> {
    let inputs = [query, key, value, decay, rate];
    linear_attention(Rule::SelectiveScan, inputs, state, pages)
}

/// The state space models of the first Mamba: [`selective_scan`] for many heads with one
/// value each, where each value of a state fades at its own speed.
///
/// `query` and `key` are `[length, dim]` and the same for all heads, and `value` is
/// `[length, heads]`. `speed` is `[heads, dim]`, below 0, and `rate` is `[length, heads]`,
/// both `F32`. `state` is `[slots, heads, dim]`, either `F32` or `F16`. For each position,
/// in order, a head does this:
///
/// 1. Its state is multiplied by `exp(rate * speed)`.
/// 2. `key`, multiplied by `value` and `rate`, is added to it.
/// 3. The result is the sum of the state multiplied by `query`.
///
/// Papers call `key` B, `query` C, `value` x, `speed` A and `rate` Δ.
#[doc(alias = "mamba")]
#[doc(alias = "ssm")]
pub fn selective_scan_each(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    speed: &Tensor,
    rate: &Tensor,
    state: &Tensor,
    pages: &Pages,
) -> Result<Tensor> {
    let (&[length, dim], &[rows, heads], &[slots, ..]) =
        (query.shape(), value.shape(), state.shape())
    else {
        return shape_error(format!(
            "query is {:?}, value is {:?} and state is {:?}",
            query.shape(),
            value.shape(),
            state.shape()
        ));
    };
    if state.shape() != [slots, heads, dim] {
        return shape_error(format!(
            "state is {:?} for {heads} heads with {dim} values",
            state.shape()
        ));
    }
    // A copy of the state would lose what is written to it.
    check_packed("selective_scan_each", state)?;
    let query = query.reshape([length, 1, dim])?;
    let key = key.reshape([length, 1, dim])?;
    let value = value.reshape([rows, heads, 1])?;
    let state = state.reshape([slots, heads, dim, 1])?;
    let inputs = [&query, &key, &value, speed, rate];
    linear_attention(Rule::SelectiveScanEach, inputs, &state, pages)?.reshape([rows, heads])
}

fn linear_attention(
    rule: Rule,
    [query, key, value, decay, rate]: [&Tensor; 5],
    state: &Tensor,
    pages: &Pages,
) -> Result<Tensor> {
    let name = match rule {
        Rule::GatedDelta => "gated_delta",
        Rule::SelectiveScan => "selective_scan",
        Rule::SelectiveScanEach => "selective_scan_each",
    };
    check_float(name, query)?;
    for (other, dtype) in [
        (key, query.dtype()),
        (value, query.dtype()),
        (decay, DType::F32),
        (rate, DType::F32),
    ] {
        check_dtype(name, other, dtype)?;
        query.check_device(other)?;
    }
    if state.dtype() != DType::F16 {
        check_dtype(name, state, DType::F32)?;
    }
    query.check_device(state)?;
    query.check_device(pages.positions())?;
    let slots = match (key.shape(), value.shape(), state.shape()) {
        (&[length, key_heads, dim], &[rows, heads, value_dim], &[slots, ref table @ ..])
            if query.shape() == key.shape()
                && rows == length
                && key_heads > 0
                && heads % key_heads == 0
                && dim > 0
                && match rule {
                    Rule::SelectiveScanEach => decay.shape() == [heads, dim],
                    Rule::GatedDelta if decay.shape().len() == 3 => {
                        decay.shape() == [length, heads, dim]
                    }
                    _ => decay.shape() == [length, heads],
                }
                && rate.shape() == [length, heads]
                && table == [heads, dim, value_dim] =>
        {
            slots
        }
        _ => {
            return shape_error(format!(
                "query is {:?}, key is {:?}, value is {:?}, decay is {:?}, rate is {:?} and \
                 state is {:?}",
                query.shape(),
                key.shape(),
                value.shape(),
                decay.shape(),
                rate.shape(),
                state.shape()
            ));
        }
    };
    pages.check_states(value.shape()[0], slots)?;
    check_packed(name, state)?;
    let (query, key, value) = (packed_rows(query)?, packed_rows(key)?, packed_rows(value)?);
    let (decay, rate) = (decay.contiguous()?, rate.contiguous()?);
    let out = like(&value)?;
    if !out.is_empty() {
        let inputs = LinearAttention {
            rule,
            query: query.view(),
            key: key.view(),
            value: value.view(),
            decay: decay.view(),
            rate: rate.view(),
            state: state.view(),
            pages: pages.view(),
        };
        let device = query.device();
        device
            .backend()
            .linear_attention(device.policy(), inputs, out.view())?;
    }
    Ok(out)
}
