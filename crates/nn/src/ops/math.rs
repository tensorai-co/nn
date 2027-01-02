use nn_core::{Binary, DType, Reduce, Result, Unary};

use super::{check_dtype, check_float, joint_shape, like, shape_error};
use crate::Tensor;

fn binary(operation: Binary, name: &'static str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    check_float(name, a)?;
    check_dtype(name, b, a.dtype())?;
    a.check_device(b)?;
    let shape = joint_shape(a, b);
    let (a, b) = (a.expand(&shape)?, b.expand(&shape)?);
    let out = like(&a)?;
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

/// `a - b`. Dimensions of size 1 are repeated to match.
pub fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(Binary::Sub, "sub", a, b)
}

/// `a * b`, value by value. Dimensions of size 1 are repeated to match.
///
/// [`affine`] multiplies by a number.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(Binary::Mul, "mul", a, b)
}

/// `a / b`, value by value. Dimensions of size 1 are repeated to match.
pub fn div(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(Binary::Div, "div", a, b)
}

/// The GLU activation: `x * sigmoid(gate)`. Dimensions of size 1 are repeated to match.
pub fn glu(x: &Tensor, gate: &Tensor) -> Result<Tensor> {
    binary(Binary::Glu, "glu", x, gate)
}

/// The SwiGLU activation: `silu(gate) * x`.
pub fn swiglu(gate: &Tensor, x: &Tensor) -> Result<Tensor> {
    swiglu_with(gate, x, SwigluOptions::default())
}

/// The numbers in [`swiglu_with`]. The default is [`swiglu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwigluOptions {
    /// Multiplies the gate inside of the sigmoid.
    pub alpha: f32,
    /// Is added to `x`.
    pub beta: f32,
    /// Limits the gate to at most this value, and `x` to the range from `-limit` to
    /// `limit`, before everything else.
    pub limit: f32,
}

impl Default for SwigluOptions {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
            limit: f32::INFINITY,
        }
    }
}

/// A SwiGLU activation with other numbers, as in gpt-oss:
/// `gate * sigmoid(alpha * gate) * (x + beta)`.
pub fn swiglu_with(gate: &Tensor, x: &Tensor, options: SwigluOptions) -> Result<Tensor> {
    let SwigluOptions { alpha, beta, limit } = options;
    if limit.is_nan() || limit < 0.0 {
        return shape_error(format!("cannot limit values to {limit}"));
    }
    binary(Binary::Swiglu { alpha, beta, limit }, "swiglu", gate, x)
}

fn unary(operation: Unary, name: &'static str, x: &Tensor) -> Result<Tensor> {
    check_float(name, x)?;
    let x = x.contiguous()?;
    let out = like(&x)?;
    if !x.is_empty() {
        x.device()
            .backend()
            .unary(operation, x.view(), out.view())?;
    }
    Ok(out)
}

/// The SiLU activation, also called Swish: `x * sigmoid(x)`.
#[doc(alias = "swish")]
pub fn silu(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Silu, "silu", x)
}

/// `1 / (1 + exp(-x))`
pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Sigmoid, "sigmoid", x)
}

/// The larger of `x` and 0.
pub fn relu(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Relu, "relu", x)
}

/// The hyperbolic tangent.
pub fn tanh(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Tanh, "tanh", x)
}

/// `e` to the power of `x`.
pub fn exp(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Exp, "exp", x)
}

/// The square root. Values below 0 give NaN.
pub fn sqrt(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Sqrt, "sqrt", x)
}

/// `ln(1 + exp(x))`
pub fn softplus(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Softplus, "softplus", x)
}

/// The GELU activation: `x` times the normal distribution up to `x`.
///
/// Models that were trained with the approximation need [`gelu_tanh`].
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    unary(Unary::Gelu, "gelu", x)
}

/// The GELU activation, approximated with [`tanh`].
pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    unary(Unary::GeluTanh, "gelu_tanh", x)
}

/// The [xIELU](https://arxiv.org/abs/2411.13010) activation. It bends above and below 0, and
/// its slope never stops growing.
///
/// Above 0, this is `positive * x * x + x / 2`, and below it is
/// `negative * (exp(x) - 1 - x) + x / 2`. Models learn both numbers.
pub fn xielu(x: &Tensor, positive: f32, negative: f32) -> Result<Tensor> {
    unary(Unary::Xielu { positive, negative }, "xielu", x)
}

/// Limits every value to the range from `min` to `max`.
pub fn clamp(x: &Tensor, min: f32, max: f32) -> Result<Tensor> {
    if min > max {
        return shape_error(format!("cannot clamp to the range from {min} to {max}"));
    }
    unary(Unary::Clamp { min, max }, "clamp", x)
}

/// `x * scale + offset`, with plain numbers.
#[doc(alias = "scale")]
pub fn affine(x: &Tensor, scale: f32, offset: f32) -> Result<Tensor> {
    unary(Unary::Affine { scale, offset }, "affine", x)
}

fn reduce(operation: Reduce, name: &'static str, x: &Tensor, dim: usize) -> Result<Tensor> {
    check_float(name, x)?;
    x.check_dim(dim)?;
    if x.shape()[dim] == 0 {
        return shape_error(format!(
            "`{name}` has no values in dimension {dim} of {:?}",
            x.shape()
        ));
    }
    let mut shape = x.shape().to_vec();
    shape.remove(dim);
    let out = Tensor::uninitialized(shape, x.dtype(), x.device())?;
    if !out.is_empty() {
        x.device()
            .backend()
            .reduce(operation, x.view(), dim, out.view())?;
    }
    Ok(out)
}

/// The sum over one dimension, which is removed.
pub fn sum(x: &Tensor, dim: usize) -> Result<Tensor> {
    reduce(Reduce::Sum, "sum", x, dim)
}

/// Adds up `each` rows, each multiplied by its own weight.
///
/// `x` is `[count, each, dim]`, and `weights` is `F32` and `[count, each]`. The result is
/// `[count, dim]`, with the type of `x`.
pub fn weighted_sum(x: &Tensor, weights: &Tensor) -> Result<Tensor> {
    check_float("weighted_sum", x)?;
    check_dtype("weighted_sum", weights, DType::F32)?;
    x.check_device(weights)?;
    let &[count, each, dim] = x.shape() else {
        let message = format!("x is {:?}, expected [count, each, dim]", x.shape());
        return shape_error(message);
    };
    if weights.shape() != [count, each] || each == 0 {
        let expected = [count, each.max(1)];
        let message = format!("weights are {:?}, expected {expected:?}", weights.shape());
        return shape_error(message);
    }
    let (x, weights) = (x.contiguous()?, weights.contiguous()?);
    let out = Tensor::uninitialized(vec![count, dim], x.dtype(), x.device())?;
    if !out.is_empty() {
        x.device()
            .backend()
            .weighted_sum(x.view(), weights.view(), out.view())?;
    }
    Ok(out)
}

/// The mean over one dimension, which is removed.
pub fn mean(x: &Tensor, dim: usize) -> Result<Tensor> {
    reduce(Reduce::Mean, "mean", x, dim)
}

/// The largest value in one dimension, which is removed. NaN is skipped.
pub fn max(x: &Tensor, dim: usize) -> Result<Tensor> {
    reduce(Reduce::Max, "max", x, dim)
}

/// Puts `value` where `mask` is true.
///
/// `mask` is `Bool`. Dimensions of size 1 are repeated to match.
pub fn masked_fill(x: &Tensor, mask: &Tensor, value: f32) -> Result<Tensor> {
    check_float("masked_fill", x)?;
    check_dtype("masked_fill", mask, DType::Bool)?;
    x.check_device(mask)?;
    let shape = joint_shape(x, mask);
    let (x, mask) = (x.expand(&shape)?, mask.expand(&shape)?);
    let out = like(&x)?;
    if !out.is_empty() {
        x.device()
            .backend()
            .masked_fill(x.view(), mask.view(), value, out.view())?;
    }
    Ok(out)
}
