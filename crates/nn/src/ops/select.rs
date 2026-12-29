use nn_core::{DType, Error, Result};

use super::{check_dtype, check_float, last, shape_error, with_last};
use crate::Tensor;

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

/// How many values `top_k` sorts at a time
const SORTED: usize = 1 << 22;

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
    if x.is_empty() {
        return Ok((values, indices));
    }
    let rows = x.len() / size;
    if x.device().backend().prefers_sort(rows, size, count) {
        let x = x.reshape([rows, size])?;
        let (all_values, all_indices) = (
            values.reshape([rows, count])?,
            indices.reshape([rows, count])?,
        );
        // Sorting needs 16 bytes for each value, so this takes a few rows at a time.
        let step = (SORTED / size).max(1);
        for start in (0..rows).step_by(step) {
            let part = start..rows.min(start + step);
            let x = x.slice(0, part.clone())?;
            let best = argsort(&x, true)?.slice(1, 0..count)?;
            all_values
                .slice(0, part.clone())?
                .fill_from(&gather(&x, &best)?)?;
            all_indices.slice(0, part)?.fill_from(&best)?;
        }
        return Ok((values, indices));
    }
    x.device()
        .backend()
        .top_k(x.view(), values.view(), indices.view())?;
    Ok((values, indices))
}

/// The `I32` positions that sort the last dimension.
///
/// `x` holds floats or `I32`. Equal values keep their order, and NaN comes
/// last. To undo a sort, sort the positions: `argsort(positions, false)` tells
/// where each value went.
pub fn argsort(x: &Tensor, descending: bool) -> Result<Tensor> {
    if x.dtype() != DType::I32 {
        check_float("argsort", x)?;
    }
    last("argsort", x)?;
    let x = x.contiguous()?;
    let out = Tensor::uninitialized(x.shape().into(), DType::I32, x.device())?;
    if !x.is_empty() {
        x.device()
            .backend()
            .argsort(x.view(), descending, out.view())?;
    }
    Ok(out)
}

/// Joins tensors along a dimension. All other dimensions match.
#[doc(alias = "concat")]
pub fn cat(tensors: &[&Tensor], dim: usize) -> Result<Tensor> {
    let Some(first) = tensors.first() else {
        return shape_error("`cat` needs at least one tensor".into());
    };
    first.check_dim(dim)?;
    let mut shape = first.shape().to_vec();
    shape[dim] = 0;
    for x in tensors {
        check_dtype("cat", x, first.dtype())?;
        let size = x.shape().get(dim).copied().unwrap_or(0);
        shape[dim] += size;
        let mut expected = shape.clone();
        expected[dim] = size;
        if x.shape() != expected {
            return Err(Error::Shape(format!(
                "cannot join {:?} and {:?} along dimension {dim}",
                first.shape(),
                x.shape()
            )));
        }
    }
    let out = Tensor::uninitialized(shape, first.dtype(), first.device())?;
    let mut start = 0;
    for x in tensors {
        let end = start + x.shape()[dim];
        out.slice(dim, start..end)?.fill_from(x)?;
        start = end;
    }
    Ok(out)
}
