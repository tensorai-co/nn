use nn_core::{DType, Result};

use super::{argsort, check_dtype, check_float, last, shape_error, with_last};
use crate::{Tensor, Weight};

/// Multiplies by the transpose of `weight` and adds `bias`.
///
/// `x` is `[.., in]`, `weight` is `[out, in]`, and `bias` is `[out]`. All
/// have the same type, unless `weight` is [`Quantized`](crate::Quantized). The
/// result is `[.., out]`.
pub fn linear(x: &Tensor, weight: impl Into<Weight>, bias: Option<&Tensor>) -> Result<Tensor> {
    check_float("linear", x)?;
    let weight = weight.into().prepare("linear", x)?;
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
    let x = x.contiguous()?;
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

/// Multiplies each row of `x` by the transpose of the matrices that `groups`
/// picks for it, and adds a bias.
///
/// `x` is `[count, in]`, and `weight` is `[number of matrices, out, in]`. `bias` is
/// `[number of matrices, out]`, with the type of `x`. `groups` is `I32`, with one
/// of these shapes:
///
/// - `[count]`: one matrix for each row. The result is `[count, out]`.
/// - `[count, each]`: several for each row. The result is `[count, each, out]`.
///
/// The rows can be in any order. This runs all experts of a mixture of experts at
/// once, and [`weighted_sum`](crate::weighted_sum) adds up what they give.
///
/// A group that does not exist is handled as in [`embedding`](crate::embedding).
#[doc(alias = "mixture_of_experts")]
#[doc(alias = "moe")]
pub fn grouped_linear(
    x: &Tensor,
    weight: impl Into<Weight>,
    bias: Option<&Tensor>,
    groups: &Tensor,
) -> Result<Tensor> {
    check_float("grouped_linear", x)?;
    check_dtype("grouped_linear", groups, DType::I32)?;
    let weight = weight.into().prepare("grouped_linear", x)?;
    x.check_device(groups)?;
    let (&[count, dim], &[matrices, rows, size]) = (x.shape(), weight.shape()) else {
        return shape_error(format!(
            "x is {:?} and weight is {:?}, expected [count, in] and [matrices, out, in]",
            x.shape(),
            weight.shape()
        ));
    };
    let fits = matches!(groups.shape(), &[size] | &[size, _] if size == count);
    if size != dim || dim == 0 || matrices == 0 || !fits {
        return shape_error(format!(
            "x is {:?}, weight is {:?} and groups are {:?}",
            x.shape(),
            weight.shape(),
            groups.shape()
        ));
    }
    if let Some(bias) = bias {
        check_dtype("grouped_linear", bias, x.dtype())?;
        x.check_device(bias)?;
        if bias.shape() != [matrices, rows] {
            let expected = [matrices, rows];
            return shape_error(format!("bias is {:?}, expected {expected:?}", bias.shape()));
        }
    }
    let (x, groups) = (x.contiguous()?, groups.contiguous()?);
    let bias = bias.map(Tensor::contiguous).transpose()?;
    let shape = [groups.shape(), &[rows]].concat();
    let out = Tensor::uninitialized(shape, x.dtype(), x.device())?;
    if !out.is_empty() {
        x.device().backend().grouped_linear(
            x.device().policy(),
            x.view(),
            weight.view(),
            bias.as_ref().map(Tensor::view),
            groups.view(),
            out.view(),
        )?;
    }
    Ok(out)
}

/// The matrix product of the last two dimensions.
///
/// `a` is `[.., n, k]` and `b` is `[.., k, m]`. All other dimensions must be
/// the same. [`linear`] is faster if one side is a weight.
#[doc(alias = "bmm")]
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let wrong = || {
        shape_error(format!(
            "cannot multiply {:?} by {:?}",
            a.shape(),
            b.shape()
        ))
    };
    let dims = a.shape().len();
    if dims < 2 || b.shape().len() != dims {
        return wrong();
    }
    let ([outer @ .., n, k], [others @ .., size, m]) = (a.shape(), b.shape()) else {
        return wrong();
    };
    if outer != others || k != size {
        return wrong();
    }
    let flipped = b.transpose(dims - 2, dims - 1)?;
    let count: usize = outer.iter().product();
    let shape = [outer, &[*n, *m]].concat();
    if count == 1 {
        let (a, b) = (a.reshape([*n, *k])?, flipped.reshape([*m, *k])?);
        return linear(&a, &b, None)?.reshape(shape);
    }
    // Sorting equal values counts from 0, so row `i` belongs to matrix `i / n`.
    let zeros = Tensor::zeros([*n, count], DType::I32, a.device())?;
    let groups = argsort(&zeros, false)?
        .transpose(0, 1)?
        .reshape([count * n])?;
    let (a, b) = (
        a.reshape([count * n, *k])?,
        flipped.reshape([count, *m, *k])?,
    );
    grouped_linear(&a, &b, None, &groups)?.reshape(shape)
}
