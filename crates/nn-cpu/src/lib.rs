//! The CPU backend for `nn`.
//!
//! It is simple on purpose. Every GPU kernel is tested against it.

mod ops;

use std::sync::{PoisonError, RwLock};

use half::{bf16, f16};
use nn_core::{
    Attention, Backend, Binary, Buffer, DType, DeviceKind, Error, KernelInfo, KernelPolicy, Layout,
    LinearAttention, Norm, Pages, Reading, Reduce, Result, Rule, Unary, View, Weight,
};
use rayon::prelude::*;

/// Bytes that need no copy from another device.
struct Done(Vec<u8>);

impl Reading for Done {
    fn is_done(&self) -> Result<bool> {
        Ok(true)
    }

    fn wait(&self) -> Result<Vec<u8>> {
        Ok(self.0.clone())
    }
}

/// The CPU.
#[derive(Debug, Default)]
pub struct Cpu {
    index: usize,
}

impl Cpu {
    /// The same processor as a device of its own. It shows whether a program moves its values
    /// between devices, without two GPUs.
    pub fn numbered(index: usize) -> Self {
        Self { index }
    }
}

/// Memory in 8-byte steps, so that values of every type are aligned.
struct Memory(RwLock<Vec<u64>>);

/// Runs `f` on the bytes of `buffer`.
fn with_bytes<R>(buffer: &Buffer, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
    let memory = buffer.downcast::<Memory>()?;
    let words = memory.0.read().unwrap_or_else(PoisonError::into_inner);
    Ok(f(bytemuck::cast_slice(&words)))
}

/// Runs `f` on the bytes of `buffer`, which it may change.
fn with_bytes_mut<R>(buffer: &Buffer, f: impl FnOnce(&mut [u8]) -> R) -> Result<R> {
    let memory = buffer.downcast::<Memory>()?;
    let mut words = memory.0.write().unwrap_or_else(PoisonError::into_inner);
    Ok(f(bytemuck::cast_slice_mut(&mut words)))
}

/// The bytes that hold whole values of type `T`.
fn values<T: bytemuck::Pod>(bytes: &[u8]) -> &[T] {
    bytemuck::cast_slice(&bytes[..bytes.len() / size_of::<T>() * size_of::<T>()])
}

fn values_mut<T: bytemuck::Pod>(bytes: &mut [u8]) -> &mut [T] {
    let len = bytes.len() / size_of::<T>() * size_of::<T>();
    bytemuck::cast_slice_mut(&mut bytes[..len])
}

/// Reads values in order, converting each one.
fn collect<T: Copy, R>(from: &[T], layout: &Layout, convert: impl Fn(T) -> R) -> Vec<R> {
    if layout.is_contiguous() {
        let range = layout.offset..layout.offset + layout.len();
        return from[range].iter().map(|&v| convert(v)).collect();
    }
    let mut out = Vec::with_capacity(layout.len());
    layout.for_each(|at| out.push(convert(from[at])));
    out
}

/// Writes values in order, converting each one.
fn scatter<T, R: Copy>(to: &mut [T], layout: &Layout, from: &[R], convert: impl Fn(R) -> T) {
    let mut from = from.iter();
    layout.for_each(|at| {
        if let Some(&value) = from.next() {
            to[at] = convert(value);
        }
    });
}

fn load_f32(view: View<'_>) -> Result<Vec<f32>> {
    with_bytes(view.buffer, |bytes| match view.dtype {
        DType::F32 => collect(values::<f32>(bytes), view.layout, |v| v),
        DType::F16 => collect(values::<f16>(bytes), view.layout, f16::to_f32),
        DType::BF16 => collect(values::<bf16>(bytes), view.layout, bf16::to_f32),
        DType::F8E4M3 => collect(bytes, view.layout, ops::from_e4m3),
        _ => collect(bytes, view.layout, |v| f32::from(v != 0)),
    })
}

/// Reads any type. `f64` holds everything but very large `I64` exactly.
fn load_f64(view: View<'_>) -> Result<Vec<f64>> {
    let layout = view.layout;
    if !matches!(view.dtype, DType::I32 | DType::I64 | DType::U8 | DType::I8) {
        return Ok(load_f32(view)?.into_iter().map(f64::from).collect());
    }
    with_bytes(view.buffer, |bytes| match view.dtype {
        DType::I32 => collect(values::<i32>(bytes), layout, f64::from),
        DType::I64 => collect(values::<i64>(bytes), layout, |v| v as f64),
        DType::I8 => collect(values::<i8>(bytes), layout, f64::from),
        _ => collect(bytes, layout, f64::from),
    })
}

fn load_i32(view: View<'_>) -> Result<Vec<i32>> {
    with_bytes(view.buffer, |bytes| {
        collect(values::<i32>(bytes), view.layout, |v| v)
    })
}

fn store_f32(view: View<'_>, from: &[f32]) -> Result<()> {
    with_bytes_mut(view.buffer, |bytes| match view.dtype {
        DType::F32 => scatter(values_mut::<f32>(bytes), view.layout, from, |v| v),
        DType::F16 => scatter(values_mut::<f16>(bytes), view.layout, from, f16::from_f32),
        _ => scatter(values_mut::<bf16>(bytes), view.layout, from, bf16::from_f32),
    })
}

/// Writes any type. Values that do not fit an integer become the nearest one.
fn store_f64(view: View<'_>, from: &[f64]) -> Result<()> {
    let layout = view.layout;
    if view.dtype.is_float() {
        let from: Vec<f32> = from.iter().map(|&v| v as f32).collect();
        return store_f32(view, &from);
    }
    with_bytes_mut(view.buffer, |bytes| match view.dtype {
        DType::I32 => scatter(values_mut::<i32>(bytes), layout, from, |v| v as i32),
        DType::I64 => scatter(values_mut::<i64>(bytes), layout, from, |v| v as i64),
        DType::I8 => scatter(values_mut::<i8>(bytes), layout, from, |v| v as i8),
        DType::U8 => scatter(bytes, layout, from, |v| v as u8),
        DType::F8E4M3 => scatter(bytes, layout, from, |v| ops::to_e4m3(v as f32)),
        _ => scatter(bytes, layout, from, |v| u8::from(v != 0.0)),
    })
}

fn store_i32(view: View<'_>, from: &[i32]) -> Result<()> {
    with_bytes_mut(view.buffer, |bytes| {
        scatter(values_mut::<i32>(bytes), view.layout, from, |v| v)
    })
}

/// Copies values of one size without looking at them.
fn copy_raw<T: bytemuck::Pod>(x: View<'_>, out: View<'_>) -> Result<()> {
    let from = with_bytes(x.buffer, |bytes| {
        collect(values::<T>(bytes), x.layout, |v| v)
    })?;
    with_bytes_mut(out.buffer, |bytes| {
        scatter(values_mut::<T>(bytes), out.layout, &from, |v| v)
    })
}

/// Checks that an index is below `size`.
fn index(value: i32, size: usize) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&i| i < size)
        .ok_or_else(|| Error::Index(format!("index {value} is outside 0..{size}")))
}

/// Calls `f` with a function that writes the values of one row of a weight.
fn with_rows<R>(weight: Weight<'_>, f: impl FnOnce(&ops::Row<'_>) -> R) -> Result<R> {
    fn read<T: Copy>(from: &[T], start: usize, to: &mut [f32], convert: impl Fn(T) -> f32) {
        for (to, &from) in to.iter_mut().zip(&from[start..]) {
            *to = convert(from);
        }
    }
    let offset = weight.values.layout.offset;
    let Some(quantization) = weight.quantization else {
        return with_bytes(weight.values.buffer, |bytes| match weight.values.dtype {
            DType::F32 => f(&|row, to| {
                read(values::<f32>(bytes), offset + row * to.len(), to, |v| v);
            }),
            DType::F16 => f(&|row, to| {
                let start = offset + row * to.len();
                read(values::<f16>(bytes), start, to, f16::to_f32);
            }),
            _ => f(&|row, to| {
                let start = offset + row * to.len();
                read(values::<bf16>(bytes), start, to, bf16::to_f32);
            }),
        });
    };
    let shape = quantization.scales.shape();
    let [scale_rows, scale_columns] = [shape[shape.len() - 2], shape[shape.len() - 1]];
    let scales = load_f32(quantization.scales)?;
    let zeros = quantization.zeros.map(load_f64).transpose()?;
    let values = weight.values.shape();
    let rows = values[values.len() - 2];
    let [block_rows, block_columns] = quantization.block;
    with_bytes(weight.values.buffer, |bytes| {
        f(&|row, to| {
            let start = offset + row * (to.len() * quantization.format.bits() / 8);
            // The rows of all matrices are counted, and so are their scales.
            let scale_row = row / rows * scale_rows + row % rows / block_rows;
            for (i, to) in to.iter_mut().enumerate() {
                let scale = scale_row * scale_columns + i / block_columns;
                let zero = zeros.as_ref().map_or(0.0, |zeros| zeros[scale] as f32);
                let code = ops::code(quantization.format, &bytes[start..], i);
                *to = (code - zero) * (scales[scale] * quantization.multiplier);
            }
        })
    })
}

/// The new rows of a sequence, and where its state is.
struct Rows {
    first: usize,
    count: usize,
    slot: usize,
    is_new: bool,
}

/// [`Rule::SelectiveScanEach`]
fn selective_scan_each(inputs: LinearAttention<'_>, out: View<'_>) -> Result<()> {
    let [query, key, value] = [inputs.query, inputs.key, inputs.value].map(load_f32);
    let (query, key, value) = (query?, key?, value?);
    let (speed, rate) = (load_f32(inputs.decay)?, load_f32(inputs.rate)?);
    let mut states = load_f32(inputs.state)?;
    let (heads, dim) = (inputs.value.shape()[1], inputs.key.last());
    let mut values = vec![0.0; value.len()];
    for rows in sequences(inputs.pages)? {
        for head in 0..heads {
            let state = &mut states[(rows.slot * heads + head) * dim..][..dim];
            if rows.is_new {
                state.fill(0.0);
            }
            for row in rows.first..rows.first + rows.count {
                let at = row * heads + head;
                for (i, s) in state.iter_mut().enumerate() {
                    let keep = (rate[at] * speed[head * dim + i]).exp();
                    *s = *s * keep + key[row * dim + i] * value[at] * rate[at];
                    values[at] += query[row * dim + i] * *s;
                }
            }
        }
    }
    store_f32(inputs.state, &states)?;
    store_f32(out, &values)
}

/// The sequences that have new rows.
fn sequences(pages: Pages<'_>) -> Result<Vec<Rows>> {
    let table = load_i32(pages.sequences)?;
    let rows = table.chunks(pages.sequences.last()).map(|row| {
        let at = |i: usize| usize::try_from(row[i]).unwrap_or(0);
        Rows {
            first: at(0),
            count: at(1),
            slot: at(3),
            is_new: at(1) == at(2),
        }
    });
    Ok(rows.filter(|rows| rows.count > 0).collect())
}

impl Backend for Cpu {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn index(&self) -> usize {
        self.index
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn arch(&self) -> &str {
        std::env::consts::ARCH
    }

    fn kernels(&self) -> Vec<KernelInfo> {
        let operations = ["linear", "grouped_linear", "attention"];
        operations
            .into_iter()
            .chain(["gated_delta", "selective_scan", "selective_scan_each"])
            .map(|operation| {
                KernelInfo::new(
                    operation,
                    "portable",
                    &[DType::F32, DType::F16, DType::BF16],
                    true,
                )
            })
            .collect()
    }

    fn allocate(&self, bytes: usize) -> Result<Buffer> {
        let words = bytes.div_ceil(8);
        let mut memory = Vec::new();
        memory
            .try_reserve_exact(words)
            .map_err(|_| Error::OutOfMemory { bytes })?;
        memory.resize(words, 0);
        Ok(Buffer::new(Memory(RwLock::new(memory))))
    }

    fn write(&self, buffer: &Buffer, bytes: &[u8]) -> Result<()> {
        with_bytes_mut(buffer, |to| to[..bytes.len()].copy_from_slice(bytes))
    }

    fn zero(&self, buffer: &Buffer, bytes: usize) -> Result<()> {
        with_bytes_mut(buffer, |to| to[..bytes].fill(0))
    }

    fn read(&self, buffer: &Buffer, offset: usize, bytes: &mut [u8]) -> Result<()> {
        with_bytes(buffer, |from| {
            bytes.copy_from_slice(&from[offset..offset + bytes.len()]);
        })
    }

    fn start_read(&self, buffer: &Buffer, offset: usize, bytes: usize) -> Result<Box<dyn Reading>> {
        let mut read = vec![0; bytes];
        self.read(buffer, offset, &mut read)?;
        Ok(Box::new(Done(read)))
    }

    fn memory(&self) -> Result<Option<(usize, usize)>> {
        Ok(None)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn copy(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        if x.dtype != out.dtype {
            return store_f64(out, &load_f64(x)?);
        }
        match x.dtype.size() {
            8 => copy_raw::<u64>(x, out),
            4 => copy_raw::<u32>(x, out),
            2 => copy_raw::<u16>(x, out),
            _ => copy_raw::<u8>(x, out),
        }
    }

    fn index_copy(&self, x: View<'_>, dim: usize, indices: View<'_>, out: View<'_>) -> Result<()> {
        for (i, to) in load_i32(indices)?.into_iter().enumerate() {
            let to = index(to, out.shape()[dim])?;
            let (from, to) = (
                x.layout.slice(dim, i..i + 1),
                out.layout.slice(dim, to..to + 1),
            );
            let (from, to) = (View { layout: &from, ..x }, View { layout: &to, ..out });
            self.copy(from, to)?;
        }
        Ok(())
    }

    fn binary(&self, operation: Binary, a: View<'_>, b: View<'_>, out: View<'_>) -> Result<()> {
        let (a, b) = (load_f32(a)?, load_f32(b)?);
        let apply: &dyn Fn(f32, f32) -> f32 = match operation {
            Binary::Add => &|a, b| a + b,
            Binary::Sub => &|a, b| a - b,
            Binary::Mul => &|a, b| a * b,
            Binary::Div => &|a, b| a / b,
            Binary::Glu => &|a, b| a / (1.0 + (-b).exp()),
            Binary::Swiglu { alpha, beta, limit } => &move |a, b| {
                let a = if a > limit { limit } else { a };
                a / (1.0 + (-alpha * a).exp()) * (b.clamp(-limit, limit) + beta)
            },
            _ => return Err(Error::NoKernel(format!("no CPU kernel for {operation:?}"))),
        };
        let values: Vec<f32> = a.iter().zip(&b).map(|(&a, &b)| apply(a, b)).collect();
        store_f32(out, &values)
    }

    fn unary(&self, operation: Unary, x: View<'_>, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        let apply = |v| ops::unary(operation, v);
        values.par_iter_mut().for_each(|v| *v = apply(*v));
        store_f32(out, &values)
    }

    fn reduce(&self, operation: Reduce, x: View<'_>, dim: usize, out: View<'_>) -> Result<()> {
        // Work along the last dimension.
        let mut layout = x.layout.clone();
        let (size, stride) = (layout.shape.remove(dim), layout.strides.remove(dim));
        layout.shape.push(size);
        layout.strides.push(stride);
        let x = View {
            layout: &layout,
            ..x
        };
        let values: Vec<f32> = load_f32(x)?
            .par_chunks(size)
            .map(|row| match operation {
                Reduce::Sum => row.iter().sum(),
                Reduce::Mean => row.iter().sum::<f32>() / size as f32,
                _ => row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            })
            .collect();
        store_f32(out, &values)
    }

    fn weighted_sum(&self, x: View<'_>, weights: View<'_>, out: View<'_>) -> Result<()> {
        let dim = out.last();
        let (x, weights) = (load_f32(x)?, load_f32(weights)?);
        let mut sums = vec![0.0; out.layout.len()];
        let each = weights.len() * dim / sums.len();
        for (i, (row, weight)) in x.chunks_exact(dim).zip(weights).enumerate() {
            let sums = &mut sums[i / each * dim..][..dim];
            sums.iter_mut()
                .zip(row)
                .for_each(|(sum, x)| *sum += x * weight);
        }
        store_f32(out, &sums)
    }

    fn masked_fill(&self, x: View<'_>, mask: View<'_>, value: f32, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        for (v, masked) in values.iter_mut().zip(load_f32(mask)?) {
            if masked != 0.0 {
                *v = value;
            }
        }
        store_f32(out, &values)
    }

    fn round_rows(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        values.par_chunks_mut(x.last().max(1)).for_each(|row| {
            let largest = row.iter().fold(1e-5f32, |most, v| most.max(v.abs()));
            let scale = 127.0 / largest;
            for value in row {
                *value = (*value * scale).round_ties_even() / scale;
            }
        });
        store_f32(out, &values)
    }

    fn round_nvfp4(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        values.par_chunks_mut(16).for_each(|group| {
            let largest = group.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            let scale = (largest / 6.0).clamp(1.0 / 512.0, 448.0);
            let scale = ops::from_e4m3(ops::to_e4m3(scale));
            for value in group {
                let size = (*value / scale).abs().min(6.0);
                let step = match size {
                    ..2.0 => 0.5,
                    ..4.0 => 1.0,
                    _ => 2.0,
                };
                let size = (size / step).round_ties_even() * step;
                *value = size.copysign(*value) * scale;
            }
        });
        store_f32(out, &values)
    }

    fn softmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        values
            .par_chunks_mut(x.last().max(1))
            .for_each(ops::softmax);
        store_f32(out, &values)
    }

    fn normalize(
        &self,
        norm: Norm,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
        out: View<'_>,
    ) -> Result<()> {
        let mut values = load_f32(x)?;
        let weight = weight.map(load_f32).transpose()?;
        let bias = bias.map(load_f32).transpose()?;
        values.par_chunks_mut(x.last().max(1)).for_each(|row| {
            if norm == Norm::Layer {
                let mean = row.iter().sum::<f32>() / row.len() as f32;
                row.iter_mut().for_each(|v| *v -= mean);
            }
            let mean = ops::dot(row, row) / row.len() as f32;
            let scale = (mean + eps).sqrt().recip();
            for (i, value) in row.iter_mut().enumerate() {
                *value *= scale * weight.as_ref().map_or(1.0, |w| w[i]);
                *value += bias.as_ref().map_or(0.0, |b| b[i]);
            }
        });
        store_f32(out, &values)
    }

    fn embedding(&self, ids: View<'_>, weight: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = (weight.shape()[0], weight.shape()[1]);
        let size = weight.dtype.size();
        let ids = load_i32(ids)?
            .into_iter()
            .map(|id| index(id, rows))
            .collect::<Result<Vec<_>>>()?;
        let picked = with_bytes(weight.buffer, |bytes| {
            let mut picked = Vec::with_capacity(ids.len() * dim * size);
            for id in ids {
                let start = (weight.layout.offset + id * dim) * size;
                picked.extend_from_slice(&bytes[start..start + dim * size]);
            }
            picked
        })?;
        with_bytes_mut(out.buffer, |bytes| {
            let start = out.layout.offset * size;
            bytes[start..start + picked.len()].copy_from_slice(&picked);
        })
    }

    fn gather(&self, x: View<'_>, indices: View<'_>, out: View<'_>) -> Result<()> {
        let (size, count) = (x.last(), indices.last());
        let (values, indices) = (load_f32(x)?, load_i32(indices)?);
        let picked = indices
            .iter()
            .enumerate()
            .map(|(i, &at)| Ok(values[i / count * size + index(at, size)?]))
            .collect::<Result<Vec<_>>>()?;
        store_f32(out, &picked)
    }

    fn dequantize(&self, weight: Weight<'_>, out: View<'_>) -> Result<()> {
        let dim = out.last();
        let values = with_rows(weight, |row| {
            let mut values = vec![0.0; out.layout.len()];
            let rows = values.par_chunks_mut(dim).enumerate();
            rows.for_each(|(i, values)| row(i, values));
            values
        })?;
        store_f32(out, &values)
    }

    fn linear(
        &self,
        _: KernelPolicy,
        x: View<'_>,
        weight: Weight<'_>,
        bias: Option<View<'_>>,
        out: View<'_>,
    ) -> Result<()> {
        let (dim, rows) = (x.last(), out.last());
        let x = load_f32(x)?;
        let bias = bias.map(load_f32).transpose()?;
        let groups = vec![0; x.len() / dim];
        let mut values = with_rows(weight, |row| ops::linear(&x, dim, &groups, rows, row))?;
        if let Some(bias) = bias {
            for row in values.chunks_mut(rows) {
                row.iter_mut().zip(&bias).for_each(|(v, b)| *v += b);
            }
        }
        store_f32(out, &values)
    }

    fn grouped_linear(
        &self,
        _: KernelPolicy,
        x: View<'_>,
        weight: Weight<'_>,
        bias: Option<View<'_>>,
        groups: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        let count = weight.values.shape()[0];
        let groups = load_i32(groups)?
            .into_iter()
            .map(|group| index(group, count))
            .collect::<Result<Vec<_>>>()?;
        let (dim, rows) = (x.last(), out.last());
        let x = load_f32(x)?;
        let mut values = with_rows(weight, |row| ops::linear(&x, dim, &groups, rows, row))?;
        if let Some(bias) = bias.map(load_f32).transpose()? {
            for (row, group) in values.chunks_mut(rows).zip(groups) {
                let bias = &bias[group * rows..][..rows];
                row.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
            }
        }
        store_f32(out, &values)
    }

    fn rope(
        &self,
        x: View<'_>,
        positions: View<'_>,
        frequencies: View<'_>,
        interleaved: bool,
        out: View<'_>,
    ) -> Result<()> {
        let [_, heads, length, dim] = ops::four(x);
        let (directions, pairs) = (frequencies.shape()[0], frequencies.last());
        let batches = if directions > 1 {
            1
        } else {
            positions.shape()[0]
        };
        let mut values = load_f32(x)?;
        let (positions, frequencies) = (load_i32(positions)?, load_f32(frequencies)?);
        values.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
            let batch = i / (heads * length) % batches;
            let place = batch * length + i % length;
            let position = |direction| positions[direction * length + place] as f32;
            for i in 0..pairs {
                let (a, b) = match interleaved {
                    true => (2 * i, 2 * i + 1),
                    false => (i, i + pairs),
                };
                let angle = |direction| position(direction) * frequencies[direction * pairs + i];
                let (sin, cos) = (0..directions).map(angle).sum::<f32>().sin_cos();
                (row[a], row[b]) = (row[a] * cos - row[b] * sin, row[b] * cos + row[a] * sin);
            }
        });
        store_f32(out, &values)
    }

    fn attention(&self, _: KernelPolicy, inputs: Attention<'_>, out: View<'_>) -> Result<()> {
        let mask = inputs.mask.map(load_f32).transpose()?;
        let sink = inputs.sink.map(load_f32).transpose()?;
        let bias = inputs.bias.map(load_f32).transpose()?;
        let chosen = inputs.chosen.map(|(view, _)| load_f32(view)).transpose()?;
        let Some(pages) = inputs.pages else {
            let values = ops::attention(
                &inputs,
                ops::four(inputs.query),
                [inputs.query, inputs.key, inputs.value].map(load_f32),
                mask.as_deref(),
                sink.as_deref(),
                bias.as_deref(),
                chosen.as_deref(),
            )?;
            return store_f32(out, &values);
        };
        let table = load_i32(pages.table)?;
        let columns = pages.table.last();
        let count = |value: i32| usize::try_from(value).unwrap_or(0);
        let table_columns = pages.sequences.last();
        for (i, sequence) in load_i32(pages.sequences)?.chunks(table_columns).enumerate() {
            let [first, rows, keys] = [0, 1, 2].map(|i| count(sequence[i]));
            if rows == 0 {
                continue;
            }
            // Collect the keys, and go on as if there were only this sequence.
            let collect = |cache: View<'_>| -> Result<Vec<f32>> {
                let [_, heads, _, dim] = ops::four(cache);
                let mut all = vec![0.0; heads * keys * dim];
                for (p, start) in (0..keys).step_by(pages.page_length).enumerate() {
                    let from = count(table[i * columns + p]) * pages.page_length;
                    let length = pages.page_length.min(keys - start);
                    let layout = cache.layout.slice(2, from..from + length);
                    let page = load_f32(View {
                        layout: &layout,
                        ..cache
                    })?;
                    for (head, page) in page.chunks(length * dim).enumerate() {
                        all[(head * keys + start) * dim..][..length * dim].copy_from_slice(page);
                    }
                }
                Ok(all)
            };
            let part = |view: View<'_>| view.layout.slice(2, first..first + rows);
            let query = part(inputs.query);
            let query = View {
                layout: &query,
                ..inputs.query
            };
            let of_rows = |all: Option<View<'_>>| -> Result<Option<Vec<f32>>> {
                let one = |view: View<'_>| {
                    let layout = &part(view);
                    load_f32(View { layout, ..view })
                };
                all.map(one).transpose()
            };
            let (sink, bias) = (of_rows(inputs.sink)?, of_rows(inputs.bias)?);
            let blocks = inputs.chosen.map_or(0, |(view, _)| view.last());
            let chosen = chosen.as_deref();
            let chosen = chosen.map(|all| &all[first * blocks..][..rows * blocks]);
            let sees_ahead = sequence.last().is_some_and(|&value| value != 0);
            let inputs = Attention {
                causal: inputs.causal && (inputs.only_past || !sees_ahead),
                ..inputs
            };
            let values = ops::attention(
                &inputs,
                ops::four(query),
                [load_f32(query), collect(inputs.key), collect(inputs.value)],
                None,
                sink.as_deref(),
                bias.as_deref(),
                chosen,
            )?;
            let layout = part(out);
            store_f32(
                View {
                    layout: &layout,
                    ..out
                },
                &values,
            )?;
        }
        Ok(())
    }

    fn causal_conv1d(
        &self,
        x: View<'_>,
        weight: View<'_>,
        state: View<'_>,
        pages: Pages<'_>,
        silu: bool,
        out: View<'_>,
    ) -> Result<()> {
        let (size, channels) = (weight.shape()[0], weight.last());
        let (x, weight, mut states) = (load_f32(x)?, load_f32(weight)?, load_f32(state)?);
        let kept = (size - 1) * channels;
        let mut values = vec![0.0; x.len()];
        for rows in sequences(pages)? {
            // The rows that were kept, and the new ones after them
            let mut all = vec![0.0; kept];
            let state = &mut states[rows.slot * kept..][..kept];
            if !rows.is_new {
                all.copy_from_slice(state);
            }
            let range = rows.first * channels..(rows.first + rows.count) * channels;
            all.extend_from_slice(&x[range.clone()]);
            for (i, value) in values[range].iter_mut().enumerate() {
                let products = (0..size).map(|k| {
                    let at = k * channels + i % channels;
                    all[i / channels * channels + at] * weight[at]
                });
                *value = products.sum();
                if silu {
                    *value = ops::silu(*value);
                }
            }
            state.copy_from_slice(&all[all.len() - kept..]);
        }
        store_f32(state, &states)?;
        store_f32(out, &values)
    }

    fn linear_attention(
        &self,
        _: KernelPolicy,
        inputs: LinearAttention<'_>,
        out: View<'_>,
    ) -> Result<()> {
        let run = match inputs.rule {
            Rule::GatedDelta => ops::gated_delta,
            Rule::SelectiveScan => ops::selective_scan,
            Rule::SelectiveScanEach => return selective_scan_each(inputs, out),
        };
        let views = [inputs.query, inputs.key, inputs.value];
        let views = [views[0], views[1], views[2], inputs.decay, inputs.rate];
        let loaded = views.map(load_f32);
        let [query, key, value, decay, rate] = loaded;
        let (query, key, value) = (query?, key?, value?);
        let (decay, rate, mut states) = (decay?, rate?, load_f32(inputs.state)?);
        let (key_heads, key_dim) = (inputs.key.shape()[1], inputs.key.last());
        let (heads, value_dim) = (inputs.value.shape()[1], inputs.value.last());
        let mut values = vec![0.0; value.len()];
        for rows in sequences(inputs.pages)? {
            for head in 0..heads {
                let state = (rows.slot * heads + head) * key_dim * value_dim;
                let state = &mut states[state..][..key_dim * value_dim];
                if rows.is_new {
                    state.fill(0.0);
                }
                for row in rows.first..rows.first + rows.count {
                    let at = row * heads + head;
                    let mut keep = 1.0;
                    if inputs.decay.shape().len() == 3 {
                        let decay = &decay[at * key_dim..][..key_dim];
                        for (values, keep) in state.chunks_mut(value_dim).zip(decay) {
                            values.iter_mut().for_each(|v| *v *= keep);
                        }
                    } else {
                        keep = decay[at];
                    }
                    let from = (row * key_heads + head * key_heads / heads) * key_dim;
                    run(
                        [&query[from..][..key_dim], &key[from..][..key_dim]],
                        &value[at * value_dim..][..value_dim],
                        [keep, rate[at]],
                        state,
                        &mut values[at * value_dim..][..value_dim],
                    );
                }
            }
        }
        store_f32(inputs.state, &states)?;
        store_f32(out, &values)
    }

    fn argmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let values = load_f32(x)?;
        let best: Vec<i32> = values
            .par_chunks(x.last())
            .map(|row| ops::largest(row, 1)[0])
            .collect();
        store_i32(out, &best)
    }

    fn top_k(&self, x: View<'_>, values: View<'_>, indices: View<'_>) -> Result<()> {
        let from = load_f32(x)?;
        let best: Vec<i32> = from
            .par_chunks(x.last())
            .flat_map_iter(|row| ops::largest(row, values.last()))
            .collect();
        let picked: Vec<f32> = best
            .iter()
            .enumerate()
            .map(|(i, &at)| from[i / values.last() * x.last() + at as usize])
            .collect();
        store_f32(values, &picked)?;
        store_i32(indices, &best)
    }

    fn argsort(&self, x: View<'_>, descending: bool, out: View<'_>) -> Result<()> {
        // `f64` holds every `I32` exactly.
        let values: Vec<f64> = match x.dtype {
            DType::I32 => load_i32(x)?.into_iter().map(f64::from).collect(),
            _ => load_f32(x)?.into_iter().map(f64::from).collect(),
        };
        let order: Vec<i32> = values
            .par_chunks(x.last())
            .flat_map_iter(|row| ops::argsort(row, descending))
            .collect();
        store_i32(out, &order)
    }
}
