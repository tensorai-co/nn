//! The math, on plain slices of `f32`.

use std::cmp::Ordering;

use nn_core::{Attention, Format, Result, Unary, View};
use rayon::prelude::*;

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn unary(operation: Unary, x: f32) -> f32 {
    match operation {
        Unary::Silu => silu(x),
        Unary::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        // Unlike `max`, these comparisons keep NaN.
        Unary::Relu => {
            if x < 0.0 {
                0.0
            } else {
                x
            }
        }
        Unary::Clamp { min, .. } if x < min => min,
        Unary::Clamp { max, .. } if x > max => max,
        Unary::Clamp { .. } => x,
        Unary::Tanh => x.tanh(),
        Unary::Exp => x.exp(),
        Unary::Sqrt => x.sqrt(),
        Unary::Softplus => (-x.abs()).exp().ln_1p() + x.max(0.0),
        Unary::Gelu => 0.5 * x * libm::erfcf(-x * std::f32::consts::FRAC_1_SQRT_2),
        Unary::GeluTanh => {
            let inner = (x + 0.044715 * x * x * x) * (2.0 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + inner.tanh())
        }
        Unary::Affine { scale, offset } => x * scale + offset,
        Unary::Xielu { positive, .. } if x > 0.0 => positive * x * x + 0.5 * x,
        Unary::Xielu { negative, .. } => negative * (x.exp_m1() - x) + 0.5 * x,
        // `nn` and this crate are released together, so this cannot happen.
        _ => f32::NAN,
    }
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

/// Writes the values of the numbered row of a weight.
pub type Row<'a> = dyn Fn(usize, &mut [f32]) + Sync + 'a;

/// Row `i` of the result is row `i / each` of `x` times the transpose of matrix `groups[i]`,
/// which has `rows` rows. `each` is how many times as many groups there are as rows of `x`.
pub fn linear(x: &[f32], dim: usize, groups: &[usize], rows: usize, weight: &Row<'_>) -> Vec<f32> {
    let each = (groups.len() * dim / x.len().max(1)).max(1);
    // The rows of the result that use each matrix
    let mut users = vec![Vec::new(); groups.iter().max().map_or(0, |max| max + 1)];
    for (i, &group) in groups.iter().enumerate() {
        users[group].push(i);
    }
    // One list for each row of the weights, so that each is read only once.
    let columns: Vec<Vec<f32>> = (0..users.len() * rows)
        .into_par_iter()
        .map_init(
            || vec![0.0; dim],
            |row, i| {
                let users = &users[i / rows];
                if !users.is_empty() {
                    weight(i, row);
                }
                users
                    .iter()
                    .map(|i| dot(&x[i / each * dim..][..dim], row))
                    .collect()
            },
        )
        .collect();
    let mut places = vec![0; groups.len()];
    for users in &users {
        users.iter().enumerate().for_each(|(at, &i)| places[i] = at);
    }
    let mut out = vec![0.0; groups.len() * rows];
    out.par_chunks_mut(rows.max(1))
        .enumerate()
        .for_each(|(i, out)| {
            for (out, column) in out.iter_mut().zip(&columns[groups[i] * rows..]) {
                *out = column[places[i]];
            }
        });
    out
}

pub fn from_e4m3(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let size = match (exponent, code & 7) {
        (15, 7) => f32::NAN,
        (0, _) => mantissa / 512.0,
        _ => (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    };
    if code >> 7 == 1 { -size } else { size }
}

/// Rounds to the nearest value, and to the even one if two are as near.
pub fn to_e4m3(x: f32) -> u8 {
    let sign = u8::from(x.is_sign_negative()) << 7;
    let size = x.abs();
    if size < 1.0 / 64.0 {
        return sign | (size * 512.0).round_ties_even() as u8;
    }
    let bits = size.to_bits();
    let rounded = (bits + 0x7_ffff + (bits >> 20 & 1)) >> 20;
    // The exponent starts at -7 instead of -127.
    sign | rounded.saturating_sub(120 << 3).min(0x7f) as u8
}

/// The number that code `i` stands for.
pub fn code(format: Format, bytes: &[u8], i: usize) -> f32 {
    let byte = bytes[i * format.bits() / 8];
    let half = byte >> (i % 2 * 4) & 15;
    match format {
        Format::F8E4M3 => from_e4m3(byte),
        Format::I8 => f32::from(byte as i8),
        Format::U8 => f32::from(byte),
        Format::I4 => f32::from((half << 4) as i8 >> 4),
        Format::U4 => f32::from(half),
        _ => {
            let size = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(half & 7)];
            if half > 7 { -size } else { size }
        }
    }
}

pub fn four(view: View<'_>) -> [usize; 4] {
    let shape = view.shape();
    [shape[0], shape[1], shape[2], shape[3]]
}

/// `query`, `key` and `value` are packed. A position with nothing to attend to
/// gives zeros.
pub fn attention(
    inputs: &Attention<'_>,
    [batch, heads, length, dim]: [usize; 4],
    [query, key, value]: [Result<Vec<f32>>; 3],
    mask: Option<&[f32]>,
    sink: Option<&[f32]>,
    bias: Option<&[f32]>,
    chosen: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let (blocks, block_size) = inputs
        .chosen
        .map_or((0, 1), |(view, size)| (view.last(), size));
    let distances = inputs.bias.map_or(0, |bias| bias.last());
    let (query, key, value) = (query?, key?, value?);
    let (key_heads, value_dim) = (inputs.key.shape()[1], inputs.value.last());
    let key_length = key.len() / (batch * key_heads * dim);
    let mut out = vec![0.0; batch * heads * length * value_dim];
    out.par_chunks_mut(value_dim)
        .enumerate()
        .for_each(|(i, out)| {
            let (head, row) = (i / length % heads, i % length);
            let block = i / (heads * length) * key_heads + head / (heads / key_heads);
            let start = block * key_length;
            let past = (row + 1 + key_length).saturating_sub(length);
            let end = if inputs.causal { past } else { key_length };
            let first = past.saturating_sub(inputs.window.unwrap_or(usize::MAX));
            let chosen = chosen.map(|chosen| &chosen[row * blocks..][..blocks]);
            let allowed = |j: usize| {
                let block = chosen.and_then(|chosen| chosen.get(j / block_size));
                block.is_none_or(|&chosen| chosen != 0.0)
                    && mask.is_none_or(|mask| mask[i * key_length + j] != 0.0)
            };
            let mut weights: Vec<(usize, f32)> = (first..end)
                .filter(|&j| allowed(j))
                .map(|j| {
                    let key = &key[(start + j) * dim..][..dim];
                    let score = dot(&query[i * dim..][..dim], key) * inputs.scale;
                    let score = inputs
                        .limit
                        .map_or(score, |limit| limit * (score / limit).tanh());
                    let distance = end - 1 - j;
                    let bias = bias.filter(|_| distance < distances);
                    let more = bias.map_or(0.0, |bias| bias[i * distances + distance]);
                    (j, score + more)
                })
                .collect();
            if weights.is_empty() {
                return;
            }
            let scores = weights.iter().map(|w| w.1);
            let max = scores
                .chain(sink.map(|sink| sink[i]))
                .fold(f32::NEG_INFINITY, f32::max);
            weights.iter_mut().for_each(|w| w.1 = (w.1 - max).exp());
            let sum = weights.iter().map(|w| w.1).sum::<f32>()
                + sink.map_or(0.0, |sink| (sink[i] - max).exp());
            for (j, weight) in weights {
                let value = &value[(start + j) * value_dim..][..value_dim];
                for (out, value) in out.iter_mut().zip(value) {
                    *out += weight / sum * value;
                }
            }
        });
    Ok(out)
}

/// One position of one head. `state` has a row for each value in a key.
pub fn gated_delta(
    [query, key]: [&[f32]; 2],
    value: &[f32],
    [decay, rate]: [f32; 2],
    state: &mut [f32],
    out: &mut [f32],
) {
    // Both have a length of 1.
    let unit = |x: &[f32]| -> Vec<f32> {
        let scale = (dot(x, x) + 1e-6).sqrt().recip();
        x.iter().map(|v| v * scale).collect()
    };
    let (query, key) = (unit(query), unit(key));
    state.iter_mut().for_each(|v| *v *= decay);
    // What the state has for this key, and how far that is from the value
    let mut change = vec![0.0; value.len()];
    for (row, k) in state.chunks(value.len()).zip(&key) {
        change.iter_mut().zip(row).for_each(|(c, s)| *c += k * s);
    }
    for (change, value) in change.iter_mut().zip(value) {
        *change = (value - *change) * rate;
    }
    let scale = (query.len() as f32).sqrt().recip();
    for ((row, k), q) in state.chunks_mut(value.len()).zip(&key).zip(&query) {
        for ((s, c), out) in row.iter_mut().zip(&change).zip(out.iter_mut()) {
            *s += k * c;
            *out += q * scale * *s;
        }
    }
}

/// The same for the rule that adds each value to the state.
pub fn selective_scan(
    [query, key]: [&[f32]; 2],
    value: &[f32],
    [decay, rate]: [f32; 2],
    state: &mut [f32],
    out: &mut [f32],
) {
    for ((row, k), q) in state.chunks_mut(value.len()).zip(key).zip(query) {
        for ((s, v), out) in row.iter_mut().zip(value).zip(out.iter_mut()) {
            *s = *s * decay + k * v * rate;
            *out += q * *s;
        }
    }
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

/// The positions that sort a row. NaN comes last either way.
pub fn argsort(row: &[f64], descending: bool) -> Vec<i32> {
    let mut order: Vec<i32> = (0..row.len() as i32).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (row[a as usize], row[b as usize]);
        match a.partial_cmp(&b) {
            Some(order) if descending => order.reverse(),
            Some(order) => order,
            None if a.is_nan() && b.is_nan() => Ordering::Equal,
            None => a.is_nan().cmp(&b.is_nan()),
        }
    });
    order
}
