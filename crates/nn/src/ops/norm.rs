use nn_core::{Norm, Result};

use super::{check_dtype, check_float, last, like, shape_error};
use crate::Tensor;

fn normalize(
    norm: Norm,
    name: &'static str,
    x: &Tensor,
    [weight, bias]: [Option<&Tensor>; 2],
    eps: f32,
) -> Result<Tensor> {
    check_float(name, x)?;
    let dim = last(name, x)?;
    for (what, scale) in [("weight", weight), ("bias", bias)] {
        let Some(scale) = scale else { continue };
        check_float(name, scale)?;
        x.check_device(scale)?;
        if scale.shape() != [dim] {
            return shape_error(format!("{what} is {:?}, expected [{dim}]", scale.shape()));
        }
    }
    match (weight, bias) {
        (Some(weight), Some(bias)) => check_dtype(name, bias, weight.dtype())?,
        (None, Some(_)) => return shape_error(format!("`{name}` has a bias but no weight")),
        _ => {}
    }
    // Only the values of each row have to be next to each other.
    let x = if x.strides().last() == Some(&1) {
        x.clone()
    } else {
        x.contiguous()?
    };
    let weight = weight.map(Tensor::contiguous).transpose()?;
    let bias = bias.map(Tensor::contiguous).transpose()?;
    let out = like(&x)?;
    if !x.is_empty() {
        x.device().backend().normalize(
            norm,
            x.view(),
            weight.as_ref().map(Tensor::view),
            bias.as_ref().map(Tensor::view),
            eps,
            out.view(),
        )?;
    }
    Ok(out)
}

/// Root mean square normalization over the last dimension.
///
/// Computes `x / sqrt(mean(x * x) + eps) * weight`.
pub fn rms_norm(x: &Tensor, weight: Option<&Tensor>, eps: f32) -> Result<Tensor> {
    normalize(Norm::Rms, "rms_norm", x, [weight, None], eps)
}

/// Layer normalization over the last dimension.
///
/// Subtracts the mean, divides by the standard deviation, multiplies by
/// `weight` and adds `bias`. A bias needs a weight.
pub fn layer_norm(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    normalize(Norm::Layer, "layer_norm", x, [weight, bias], eps)
}

/// Rounds each row to 8 bits: to whole steps of 1/127 of its largest absolute value.
///
/// The result has the same type as `x`. Models with weights of -1, 0 and 1, such as BitNet,
/// do this to everything that goes into a layer.
#[doc(alias = "fake_quantize")]
pub fn round_rows(x: &Tensor) -> Result<Tensor> {
    check_float("round_rows", x)?;
    last("round_rows", x)?;
    let x = x.contiguous()?;
    let out = like(&x)?;
    if !x.is_empty() {
        x.device().backend().round_rows(x.view(), out.view())?;
    }
    Ok(out)
}

/// Rounds to 4-bit floats: each 16 values of a row become multiples of one scale, as in
/// `NVFP4`. The size of a row has to be a multiple of 16.
///
/// The result has the same type as `x`. Models that were trained for a cache in `NVFP4` do this
/// to their keys and values.
#[doc(alias = "fake_quantize")]
pub fn round_nvfp4(x: &Tensor) -> Result<Tensor> {
    check_float("round_nvfp4", x)?;
    let dim = last("round_nvfp4", x)?;
    if !dim.is_multiple_of(16) {
        return shape_error(format!("a row has {dim} values, not a multiple of 16"));
    }
    let x = x.contiguous()?;
    let out = like(&x)?;
    if !x.is_empty() {
        x.device().backend().round_nvfp4(x.view(), out.view())?;
    }
    Ok(out)
}

/// Turns the last dimension into probabilities that add up to 1.
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    check_float("softmax", x)?;
    last("softmax", x)?;
    let x = x.contiguous()?;
    let out = like(&x)?;
    if !x.is_empty() {
        x.device().backend().softmax(x.view(), out.view())?;
    }
    Ok(out)
}
