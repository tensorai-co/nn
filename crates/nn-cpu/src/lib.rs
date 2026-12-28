//! The CPU backend for `nn`.
//!
//! It is simple on purpose. Every GPU kernel is tested against it.

mod ops;

use std::sync::{PoisonError, RwLock};

use half::{bf16, f16};
use nn_core::{
    Attention, Backend, Binary, Buffer, DType, DeviceKind, Error, KernelInfo, KernelPolicy, Layout,
    Result, View,
};
use rayon::prelude::*;

/// The CPU.
#[derive(Debug, Default)]
pub struct Cpu;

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
        DType::I32 => collect(values::<i32>(bytes), view.layout, |v| v as f32),
        _ => collect(bytes, view.layout, |v| f32::from(v != 0)),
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
        DType::BF16 => scatter(values_mut::<bf16>(bytes), view.layout, from, bf16::from_f32),
        DType::I32 => scatter(values_mut::<i32>(bytes), view.layout, from, |v| v as i32),
        _ => scatter(bytes, view.layout, from, |v| u8::from(v != 0.0)),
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

impl Backend for Cpu {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn index(&self) -> usize {
        0
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn arch(&self) -> &str {
        std::env::consts::ARCH
    }

    fn kernels(&self) -> Vec<KernelInfo> {
        ["linear", "attention"]
            .map(|operation| {
                KernelInfo::new(
                    operation,
                    "portable",
                    &[DType::F32, DType::F16, DType::BF16],
                    true,
                )
            })
            .into()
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

    fn read(&self, buffer: &Buffer, offset: usize, bytes: &mut [u8]) -> Result<()> {
        with_bytes(buffer, |from| {
            bytes.copy_from_slice(&from[offset..offset + bytes.len()]);
        })
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn copy(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        if x.dtype != out.dtype {
            return store_f32(out, &load_f32(x)?);
        }
        match x.dtype.size() {
            4 => copy_raw::<u32>(x, out),
            2 => copy_raw::<u16>(x, out),
            _ => copy_raw::<u8>(x, out),
        }
    }

    fn binary(&self, operation: Binary, a: View<'_>, b: View<'_>, out: View<'_>) -> Result<()> {
        let (a, b) = (load_f32(a)?, load_f32(b)?);
        let apply = match operation {
            Binary::Add => |a, b| a + b,
            Binary::Mul => |a, b| a * b,
            Binary::Swiglu => |a, b| ops::silu(a) * b,
            _ => return Err(Error::NoKernel(format!("no CPU kernel for {operation:?}"))),
        };
        let values: Vec<f32> = a.iter().zip(&b).map(|(&a, &b)| apply(a, b)).collect();
        store_f32(out, &values)
    }

    fn silu(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let values: Vec<f32> = load_f32(x)?.into_iter().map(ops::silu).collect();
        store_f32(out, &values)
    }

    fn softmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        values
            .par_chunks_mut(x.last().max(1))
            .for_each(ops::softmax);
        store_f32(out, &values)
    }

    fn rms_norm(&self, x: View<'_>, weight: View<'_>, eps: f32, out: View<'_>) -> Result<()> {
        let mut values = load_f32(x)?;
        let weight = load_f32(weight)?;
        values.par_chunks_mut(x.last().max(1)).for_each(|row| {
            let mean = ops::dot(row, row) / row.len() as f32;
            let scale = (mean + eps).sqrt().recip();
            for (value, weight) in row.iter_mut().zip(&weight) {
                *value *= scale * weight;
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

    fn linear(
        &self,
        _: KernelPolicy,
        x: View<'_>,
        weight: View<'_>,
        bias: Option<View<'_>>,
        out: View<'_>,
    ) -> Result<()> {
        let x = load_f32(x)?;
        let bias = bias.map(load_f32).transpose()?;
        let [rows, dim] = [weight.shape()[0], weight.shape()[1]];
        let range = weight.layout.offset..weight.layout.offset + rows * dim;
        let mut values = with_bytes(weight.buffer, |bytes| match weight.dtype {
            DType::F32 => ops::linear(&x, &self::values::<f32>(bytes)[range], rows, dim, |v| v),
            DType::F16 => ops::linear(
                &x,
                &self::values::<f16>(bytes)[range],
                rows,
                dim,
                f16::to_f32,
            ),
            _ => ops::linear(
                &x,
                &self::values::<bf16>(bytes)[range],
                rows,
                dim,
                bf16::to_f32,
            ),
        })?;
        if let Some(bias) = bias {
            for row in values.chunks_mut(rows) {
                row.iter_mut().zip(&bias).for_each(|(v, b)| *v += b);
            }
        }
        store_f32(out, &values)
    }

    fn rope(
        &self,
        x: View<'_>,
        positions: View<'_>,
        frequencies: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        let [_, heads, length, dim] = ops::four(x);
        let batches = positions.shape()[0];
        let mut values = load_f32(x)?;
        let (positions, frequencies) = (load_i32(positions)?, load_f32(frequencies)?);
        values.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
            let batch = i / (heads * length) % batches;
            let position = positions[batch * length + i % length] as f32;
            let (left, right) = row.split_at_mut(dim / 2);
            for ((a, b), frequency) in left.iter_mut().zip(right).zip(&frequencies) {
                let (sin, cos) = (position * frequency).sin_cos();
                (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
            }
        });
        store_f32(out, &values)
    }

    fn attention(&self, _: KernelPolicy, inputs: Attention<'_>, out: View<'_>) -> Result<()> {
        let mask = inputs.mask.map(load_f32).transpose()?;
        let values = ops::attention(
            &inputs,
            &load_f32(inputs.query)?,
            &load_f32(inputs.key)?,
            &load_f32(inputs.value)?,
            mask.as_deref(),
        );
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
}
