//! The math, on plain slices of `f32`.

use nn_core::{Attention, View};
use rayon::prelude::*;

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Sums eight at a time, which the compiler turns into vector instructions.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0; 8];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>() + rest
}

pub fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter_mut().for_each(|v| *v = (*v - max).exp());
    let sum: f32 = row.iter().sum();
    row.iter_mut().for_each(|v| *v /= sum);
}

/// `x` times the transpose of `weight`.
pub fn linear<T: Copy + Sync>(
    x: &[f32],
    weight: &[T],
    rows: usize,
    dim: usize,
    convert: impl Fn(T) -> f32 + Sync,
) -> Vec<f32> {
    let count = x.len() / dim.max(1);
    let mut out = vec![0.0; count * rows];
    // One column of the output for each row of the weight, so that each row
    // is converted only once.
    let columns: Vec<Vec<f32>> = weight
        .par_chunks(dim.max(1))
        .map_init(Vec::new, |row, from| {
            row.clear();
            row.extend(from.iter().map(|&v| convert(v)));
            x.chunks(dim).map(|x| dot(x, row)).collect()
        })
        .collect();
    out.par_chunks_mut(rows.max(1))
        .enumerate()
        .for_each(|(i, out)| {
            for (out, column) in out.iter_mut().zip(&columns) {
                *out = column[i];
            }
        });
    out
}

pub fn four(view: View<'_>) -> [usize; 4] {
    let shape = view.shape();
    [shape[0], shape[1], shape[2], shape[3]]
}

/// A position with nothing to attend to gives zeros.
pub fn attention(
    inputs: &Attention<'_>,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    mask: Option<&[f32]>,
) -> Vec<f32> {
    let [_, heads, length, dim] = four(inputs.query);
    let [_, key_heads, key_length, _] = four(inputs.key);
    let mut out = vec![0.0; query.len()];
    out.par_chunks_mut(dim).enumerate().for_each(|(i, out)| {
        let (head, row) = (i / length % heads, i % length);
        let block = i / (heads * length) * key_heads + head / (heads / key_heads);
        let start = block * key_length * dim;
        let seen = if inputs.causal {
            (row + 1 + key_length).saturating_sub(length)
        } else {
            key_length
        };
        let allowed = |j: usize| mask.is_none_or(|mask| mask[i * key_length + j] != 0.0);
        let mut weights: Vec<(usize, f32)> = (0..seen.min(key_length))
            .filter(|&j| allowed(j))
            .map(|j| {
                let key = &key[start + j * dim..][..dim];
                (j, dot(&query[i * dim..][..dim], key) * inputs.scale)
            })
            .collect();
        let max = weights
            .iter()
            .map(|w| w.1)
            .fold(f32::NEG_INFINITY, f32::max);
        weights.iter_mut().for_each(|w| w.1 = (w.1 - max).exp());
        let sum: f32 = weights.iter().map(|w| w.1).sum();
        for (j, weight) in weights {
            let value = &value[start + j * dim..][..dim];
            for (out, value) in out.iter_mut().zip(value) {
                *out += weight / sum * value;
            }
        }
    });
    out
}

/// Positions of the largest values, largest first. NaN comes last.
pub fn largest(row: &[f32], count: usize) -> Vec<i32> {
    let before = |a: f32, b: f32| a > b || (b.is_nan() && !a.is_nan());
    if count == 1 {
        let best = (1..row.len()).fold(
            0,
            |best, i| if before(row[i], row[best]) { i } else { best },
        );
        return vec![best as i32];
    }
    let mut order: Vec<i32> = (0..row.len() as i32).collect();
    // The sort is stable, so the first one wins a tie.
    order.sort_by(|&a, &b| {
        let (a, b) = (row[a as usize], row[b as usize]);
        before(b, a).cmp(&before(a, b))
    });
    order.truncate(count);
    order
}
