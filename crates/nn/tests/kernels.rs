//! Every GPU kernel must give the same answers as the CPU.

mod common;

use common::{Random, close, gpu};
use nn::{
    AttentionOptions, DType, Device, Format, KernelPolicy, Pages, Quantized, Result, RmsNorm,
    Sequence, Tensor,
};

type Unary = fn(&Tensor) -> Result<Tensor>;

const UNARY: [(&str, Unary); 10] = [
    ("silu", nn::silu),
    ("sigmoid", nn::sigmoid),
    ("relu", nn::relu),
    ("tanh", nn::tanh),
    ("exp", nn::exp),
    ("softplus", nn::softplus),
    ("sqrt", |x| nn::sqrt(&nn::mul(x, x)?)),
    ("gelu", nn::gelu),
    ("gelu_tanh", nn::gelu_tanh),
    ("xielu", |x| nn::xielu(x, 0.8, 1.1)),
];
const FLOATS: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// Runs the same steps on the CPU and on each kernel of the GPU. Returns the
/// kernels that ran.
fn compare(
    operation: &str,
    dtype: DType,
    tolerance: f32,
    label: &str,
    run: impl Fn(&Device) -> Result<Tensor>,
) -> Vec<KernelPolicy> {
    let Some(gpu) = gpu() else { return Vec::new() };
    let mut ran = Vec::new();
    let get = |t: Tensor| t.cast(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let expected = get(run(&Device::cpu()).unwrap());
    let kernels: Vec<_> = nn::kernels(&gpu)
        .into_iter()
        .filter(|k| k.operation == operation && k.available && k.dtypes.contains(&dtype))
        .collect();
    let policies = match kernels.is_empty() {
        true => vec![KernelPolicy::Fastest],
        false => kernels
            .iter()
            .map(|k| KernelPolicy::Named(k.name))
            .collect(),
    };
    for policy in policies {
        // A kernel may refuse some sizes. The automatic choice may not.
        match run(&gpu.with_kernels(policy)) {
            Ok(actual) => {
                let label = format!("{label} {dtype} {policy:?}");
                close(&label, &get(actual), &expected, tolerance);
                ran.push(policy);
            }
            Err(nn::Error::NoKernel(_)) if policy != KernelPolicy::Named("portable") => {}
            Err(error) => panic!("{label} {dtype} {policy:?}: {error}"),
        }
    }
    let actual = run(&gpu).unwrap();
    close(label, &get(actual), &expected, tolerance);
    ran
}

/// Fails if a kernel refused every size.
fn check_all_ran(operation: &str, ran: &[KernelPolicy]) {
    let Some(gpu) = gpu() else { return };
    for kernel in nn::kernels(&gpu) {
        if kernel.operation == operation && kernel.available {
            let policy = KernelPolicy::Named(kernel.name);
            assert!(ran.contains(&policy), "{policy:?} never ran");
        }
    }
}

fn random(shape: &[usize], dtype: DType, seed: u64, device: &Device) -> Result<Tensor> {
    let values = Random::new(seed).floats(shape.iter().product());
    Tensor::from_slice(&values, shape, device)?.cast(dtype)
}

/// About the rounding error of one value.
fn tolerance(dtype: DType) -> f32 {
    match dtype {
        DType::F32 => 1e-5,
        DType::F16 => 2e-3,
        _ => 1e-2,
    }
}

#[test]
fn linear() {
    let sizes = [
        [1, 1, 1],
        [1, 64, 64],
        [3, 5, 7],
        [2, 100, 24],
        [17, 33, 8],
        [64, 64, 128],
        [65, 129, 72],
        [130, 70, 1000],
        [1, 4096, 1024],
    ];
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for [count, rows, dim] in sizes {
            for bias in [false, true] {
                let label = format!("linear {count}x{dim} to {rows}, bias {bias}");
                // The error grows with the number of values that are added.
                let tolerance = tolerance(dtype) * (dim as f32).sqrt().max(1.0) * 0.5;
                ran.extend(compare("linear", dtype, tolerance, &label, |device| {
                    let x = random(&[count, dim], dtype, 1, device)?;
                    let weight = random(&[rows, dim], dtype, 2, device)?;
                    let b = random(&[rows], dtype, 3, device)?;
                    nn::linear(&x, &weight, bias.then_some(&b))
                }));
            }
        }
    }
    check_all_ran("linear", &ran);
}

/// A weight with random codes. `blocks` tells how many values share a scale.
fn quantized(
    format: Format,
    shape: &[usize],
    block: [usize; 2],
    scale_type: DType,
    device: &Device,
) -> Result<Quantized> {
    let [.., rows, dim] = shape else {
        unreachable!()
    };
    let mut random = Random::new(7);
    let outer: usize = shape[..shape.len() - 2].iter().product();
    let row_bytes = dim * format.bits() / 8;
    let mut codes: Vec<u8> = (0..outer * rows * row_bytes)
        .map(|_| random.below(256) as u8)
        .collect();
    let dtype = match format {
        Format::F8E4M3 => {
            // Large ones and NaN would hide everything else.
            codes.iter_mut().for_each(|code| *code &= 0b1011_1111);
            DType::F8E4M3
        }
        Format::I8 => DType::I8,
        _ => DType::U8,
    };
    let with = |a: usize, b: usize| [&shape[..shape.len() - 2], &[a, b]].concat();
    let codes = Tensor::from_bytes(&codes, dtype, with(*rows, row_bytes), device)?;
    let scale_shape = with(rows.div_ceil(block[0]), dim.div_ceil(block[1]));
    let count = scale_shape.iter().product();
    let scales: Vec<f32> = (0..count)
        .map(|_| 1.0 + random.below(100) as f32 / 50.0)
        .collect();
    let scales = Tensor::from_slice(&scales, scale_shape.clone(), device)?.cast(scale_type)?;
    let weight = Quantized::new(format, codes, scales, block)?.with_multiplier(0.25);
    let zeros: Vec<u8> = (0..count).map(|_| random.below(16) as u8).collect();
    if matches!(
        (format, block),
        (Format::U4, [1, 32]) | (Format::U8, [1, 16])
    ) {
        // As in GGUF files
        let zeros: Vec<_> = zeros.iter().map(|&zero| f32::from(zero) * 0.7).collect();
        let zeros = Tensor::from_slice(&zeros, scale_shape, device)?.cast(DType::F16)?;
        return weight.with_zeros(zeros);
    }
    match format {
        Format::U4 | Format::U8 => {
            weight.with_zeros(Tensor::from_slice(&zeros, scale_shape, device)?)
        }
        Format::I8 => {
            let zeros = Tensor::from_slice(&zeros, scale_shape, device)?.cast(DType::I8)?;
            weight.with_zeros(zeros)
        }
        _ => Ok(weight),
    }
}

#[test]
fn quantized_weights() {
    use Format::*;
    let blocks = [
        (F8E4M3, [128, 128], DType::F32),
        (F8E4M3, [1, 1 << 20], DType::BF16),
        (I8, [1, 1 << 20], DType::F32),
        (U8, [1, 64], DType::F16),
        (I4, [1, 128], DType::F32),
        (U4, [1, 32], DType::F16),
        (U4, [1, 64], DType::F16),
        (U8, [1, 16], DType::F16),
        (I8, [1, 32], DType::F16),
        (F4E2M1, [1, 16], DType::F8E4M3),
        (F4E2M1, [1, 32], DType::BF16),
        (I4, [1, 32], DType::F16),
    ];
    // rows of x, groups, out, in
    let sizes = [
        [1, 1, 8, 32],
        [3, 2, 17, 48],
        [2, 1, 9, 10],
        [70, 1, 200, 256],
        [300, 3, 130, 416],
        [1, 1, 1000, 1024],
        [20, 5, 300, 704],
        [90, 2, 129, 96],
    ];
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for (format, block, scale_type) in blocks {
            for [count, groups, rows, dim] in sizes {
                let label = format!("{format:?} {block:?} {count}x{dim} to {groups}x{rows}");
                let limit = tolerance(dtype) * (dim as f32).sqrt() * 0.5;
                compare("dequantize", dtype, tolerance(dtype), &label, |device| {
                    quantized(format, &[rows, dim], block, scale_type, device)?.dequantize(dtype)
                });
                ran.extend(compare("linear", dtype, limit, &label, |device| {
                    let weight = quantized(format, &[rows, dim], block, scale_type, device)?;
                    let bias = random(&[rows], dtype, 3, device)?;
                    let x = random(&[count, dim], dtype, 1, device)?;
                    nn::linear(&x, &weight, Some(&bias))
                }));
                compare("grouped_linear", dtype, limit, &label, |device| {
                    let shape = [groups, rows, dim];
                    let weight = quantized(format, &shape, block, scale_type, device)?;
                    let picks: Vec<i32> = (0..count).map(|i| (i * 7 % groups) as i32).collect();
                    let picks = Tensor::from_slice(&picks, [count], device)?;
                    nn::grouped_linear(
                        &random(&[count, dim], dtype, 1, device)?,
                        &weight,
                        None,
                        &picks,
                    )
                });
                compare("grouped_linear", dtype, limit, &label, |device| {
                    let shape = [groups, rows, dim];
                    let weight = quantized(format, &shape, block, scale_type, device)?.prepare()?;
                    let bias = random(&[groups, rows], dtype, 3, device)?;
                    let x = random(&[count, dim], dtype, 1, device)?;
                    nn::grouped_linear(
                        &x,
                        &weight,
                        Some(&bias),
                        &picks([count, 3], groups, device)?,
                    )
                });
                if block[0] == 1 {
                    compare("dequantize", dtype, tolerance(dtype), &label, |device| {
                        let weight = quantized(format, &[rows, dim], block, scale_type, device)?;
                        let ids: Vec<i32> = (0..count).map(|i| (i * 5 % rows) as i32).collect();
                        let ids = Tensor::from_slice(&ids, [1, count], device)?;
                        let picked = weight.rows(&ids, dtype)?;
                        let all = nn::embedding(&ids, &weight.dequantize(dtype)?)?;
                        assert_eq!(
                            picked.cast(DType::F32)?.to_vec::<f32>()?,
                            all.cast(DType::F32)?.to_vec::<f32>()?
                        );
                        Ok(picked)
                    });
                }
                // The order of a prepared weight must not change the values.
                compare("grouped_linear", dtype, limit, &label, |device| {
                    let shape = [groups, rows, dim];
                    let weight = quantized(format, &shape, block, scale_type, device)?.prepare()?;
                    let picks: Vec<i32> = (0..count).map(|i| (i * 7 % groups) as i32).collect();
                    let picks = Tensor::from_slice(&picks, [count], device)?;
                    nn::grouped_linear(
                        &random(&[count, dim], dtype, 1, device)?,
                        &weight,
                        None,
                        &picks,
                    )
                });
                compare("dequantize", dtype, tolerance(dtype), &label, |device| {
                    let shape = [groups, rows, dim];
                    let weight = quantized(format, &shape, block, scale_type, device)?;
                    weight.prepare()?.dequantize(dtype)
                });
            }
        }
    }
    if gpu().is_some() {
        assert!(ran.contains(&KernelPolicy::Named("tensor_core")));
        assert!(ran.contains(&KernelPolicy::Named("direct")));
    }
}

/// Kernels that start to read ahead must also wait for it when the memory is busy.
/// Small inputs always arrive in time.
#[test]
fn quantized_weights_on_a_busy_gpu() {
    use Format::*;
    let Some(gpu) = gpu() else { return };
    let (count, groups, rows, dim) = (4096, 64, 1024, 2048);
    for (format, block) in [(F8E4M3, [128, 128]), (I8, [1, 1 << 20]), (I4, [1, 128])] {
        let shape = [groups, rows, dim];
        let weight = quantized(format, &shape, block, DType::F32, &gpu).unwrap();
        let run = |policy| -> Result<Vec<f32>> {
            let device = gpu.with_kernels(policy);
            let picks: Vec<i32> = (0..count).map(|i| (i * 7 % groups) as i32).collect();
            let picks = Tensor::from_slice(&picks, [count], &device)?;
            let x = random(&[count, dim], DType::BF16, 1, &device)?;
            let y = nn::grouped_linear(&x, &weight, None, &picks)?;
            y.cast(DType::F32)?.to_vec()
        };
        let expected = run(KernelPolicy::Portable).unwrap();
        let largest = expected.iter().fold(0.0f32, |most, x| most.max(x.abs()));
        for kernel in ["tensor_core", "direct"].repeat(3) {
            let got = run(KernelPolicy::Named(kernel)).unwrap();
            let errors = got.iter().zip(&expected).map(|(a, b)| (a - b).abs());
            let error = errors.fold(0.0, f32::max) / largest;
            assert!(error < 0.01, "{format:?} {kernel}: {error}");
        }
    }
}

#[test]
fn casts() {
    use DType::*;
    let types = [F32, F16, BF16, I32, Bool, U8, I8, I64, F8E4M3];
    for from in types {
        for to in types {
            compare("cast", F32, 0.0, &format!("{from} to {to}"), |device| {
                let mut values = Random::new(1).floats(300);
                values.iter_mut().for_each(|v| *v = *v * 50.0 + 20.0);
                let x = Tensor::from_slice(&values, [5, 60], device)?.cast(from)?;
                x.transpose(0, 1)?.cast(to)
            });
        }
    }
}

#[test]
fn attention() {
    // batch, heads, key heads, length, key length, head size
    let sizes = [
        [1, 1, 1, 1, 1, 32],
        [2, 4, 2, 5, 9, 64],
        [1, 8, 1, 64, 64, 128],
        [1, 6, 3, 65, 130, 64],
        [2, 2, 2, 100, 257, 96],
        [1, 4, 4, 1, 500, 128],
        [1, 2, 1, 70, 70, 256],
        [1, 2, 2, 20, 70, 72],
        [1, 2, 2, 20, 70, 80],
        [1, 2, 2, 20, 70, 160],
        [1, 2, 2, 20, 70, 192],
        [1, 2, 2, 10, 20, 48],
        [1, 3, 3, 10, 20, 7],
        // Few rows and many keys, which some kernels split into parts.
        [1, 4, 2, 1, 2049, 128],
        [2, 2, 1, 3, 1500, 64],
        [1, 2, 2, 130, 1000, 256],
        // Many heads for each key head, which some kernels compute together.
        [2, 12, 2, 70, 90, 128],
        [1, 32, 1, 3, 300, 64],
        [1, 7, 1, 2, 40, 256],
        [1, 256, 1, 1, 20, 32],
    ];
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for [batch, heads, key_heads, length, key_length, dim] in sizes {
            // With one mask for all heads, or one for each
            let options = [(false, 0), (true, 0), (false, 1), (true, 1), (true, heads)];
            for (causal, masks) in options {
                let label = format!(
                    "attention {batch}x{heads}/{key_heads}x{length}/{key_length}x{dim}, \
                     causal {causal}, masks {masks}"
                );
                ran.extend(compare(
                    "attention",
                    dtype,
                    tolerance(dtype),
                    &label,
                    |device| {
                        let q = random(&[batch, heads, length, dim], dtype, 1, device)?;
                        let kv = [batch, key_heads, key_length, dim];
                        let k = random(&kv, dtype, 2, device)?;
                        let v = random(&kv, dtype, 3, device)?;
                        let mut options = AttentionOptions::new().causal(causal);
                        if masks > 0 {
                            let mut random = Random::new(4);
                            let mask: Vec<bool> = (0..batch * masks * length * key_length)
                                .map(|_| random.below(3) > 0)
                                .collect();
                            let shape = [batch, masks, length, key_length];
                            options = options.mask(Tensor::from_slice(&mask, shape, device)?);
                        }
                        nn::attention(&q, &k, &v, &options)
                    },
                ));
            }
        }
    }
    check_all_ran("attention", &ran);
}

#[test]
fn attention_reads_part_of_a_cache() {
    for dtype in FLOATS {
        for (length, used) in [(1, 40), (9, 700), (70, 70)] {
            let label = format!("attention with {used} of 1024 cached keys");
            compare("attention", dtype, tolerance(dtype), &label, |device| {
                let shape = [2, 4, 1024, 64];
                let k = random(&shape, dtype, 1, device)?.slice(2, 0..used)?;
                let v = random(&shape, dtype, 2, device)?.slice(2, 0..used)?;
                let q = random(&[2, 8, length, 64], dtype, 3, device)?;
                nn::attention(&q, &k, &v, &AttentionOptions::new().causal(true))
            });
        }
    }
}

/// Different groups for each row, as `[count, each]`.
fn picks([count, each]: [usize; 2], groups: usize, device: &Device) -> Result<Tensor> {
    let picks = (0..count * each).map(|i| (i * 7 % groups) as i32);
    Tensor::from_slice(&picks.collect::<Vec<_>>(), [count, each], device)
}

#[test]
fn grouped_linear() {
    // rows of x, groups, out, in
    let sizes = [
        [1, 1, 1, 1],
        [1, 8, 256, 64],
        [5, 3, 7, 5],
        [64, 4, 130, 72],
        [200, 7, 129, 40],
        [1000, 60, 300, 128],
        [130, 1, 64, 1000],
    ];
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for [count, groups, rows, dim] in sizes {
            let label = format!("grouped_linear {count}x{dim} to {groups}x{rows}");
            let tolerance = tolerance(dtype) * (dim as f32).sqrt().max(1.0) * 0.5;
            ran.extend(compare(
                "grouped_linear",
                dtype,
                tolerance,
                &label,
                |device| {
                    let x = random(&[count, dim], dtype, 1, device)?;
                    let weight = random(&[groups, rows, dim], dtype, 2, device)?;
                    let mut random = Random::new(3);
                    let picks: Vec<i32> = (0..count).map(|_| random.below(groups) as i32).collect();
                    let picks = Tensor::from_slice(&picks, [count], device)?;
                    nn::grouped_linear(&x, &weight, None, &picks)
                },
            ));
        }
        // rows of x, matrices for each, groups, out, in
        for [count, each, groups, rows, dim] in [[1, 3, 4, 40, 24], [70, 4, 9, 130, 96]] {
            let label = format!("grouped_linear {count}x{each}x{dim} to {groups}x{rows}");
            let tolerance = tolerance(dtype) * (dim as f32).sqrt();
            ran.extend(compare(
                "grouped_linear",
                dtype,
                tolerance,
                &label,
                |device| {
                    let x = random(&[count, dim], dtype, 1, device)?;
                    let weight = random(&[groups, rows, dim], dtype, 2, device)?;
                    let bias = random(&[groups, rows], dtype, 3, device)?;
                    let picks = picks([count, each], groups, device)?;
                    nn::grouped_linear(&x, &weight, Some(&bias), &picks)
                },
            ));
        }
        compare(
            "grouped_linear",
            dtype,
            tolerance(dtype) * 4.0,
            "matmul",
            |device| {
                let a = random(&[2, 3, 33, 40], dtype, 1, device)?;
                let b = random(&[2, 3, 40, 65], dtype, 2, device)?;
                nn::matmul(&a, &b)
            },
        );
    }
    check_all_ran("grouped_linear", &ran);
}

/// About half of these are `true`.
fn some(shape: &[usize], device: &Device) -> Result<Tensor> {
    nn::relu(&random(shape, DType::F32, 9, device)?)?.cast(DType::Bool)
}

#[test]
fn attention_options() {
    // heads, key heads, length, key length, head size, value size, window
    let sizes = [
        [4, 2, 5, 9, 64, 64, 3],
        [2, 1, 130, 300, 64, 64, 70],
        [2, 2, 70, 1000, 128, 128, 64],
        [2, 2, 1, 5000, 128, 128, 4096],
        [4, 4, 3, 3000, 32, 32, 2000],
        [2, 1, 100, 200, 192, 128, 33],
        [2, 1, 150, 300, 512, 512, 90],
        [4, 2, 1, 3000, 512, 512, 2500],
        [2, 1, 20, 40, 576, 512, 100],
        [1, 1, 10, 20, 24, 1000, 1],
    ];
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for [heads, key_heads, length, key_length, dim, value_dim, window] in sizes {
            let kinds = [
                (true, 0, None, 0),
                (false, 1, None, 0),
                (true, 3, None, 0),
                (false, 0, None, 0),
                (false, 0, Some(0.7), 0),
                (true, 1, Some(5.0), 0),
                (false, 0, None, 50),
                (true, 3, Some(5.0), 200),
            ];
            let kinds = kinds
                .into_iter()
                .flat_map(|kind| [(kind, false), (kind, true)]);
            for ((windowed, sink, limit, distances), chosen) in kinds {
                let label = format!(
                    "attention {heads}/{key_heads}x{length}/{key_length}x{dim}/{value_dim}, \
                     window {window} {windowed}, sink {sink}, limit {limit:?}, \
                     {distances} distances, chosen {chosen}"
                );
                ran.extend(compare(
                    "attention",
                    dtype,
                    tolerance(dtype),
                    &label,
                    |device| {
                        let q = random(&[2, heads, length, dim], dtype, 1, device)?;
                        let k = random(&[2, key_heads, key_length, dim], dtype, 2, device)?;
                        let v = random(&[2, key_heads, key_length, value_dim], dtype, 3, device)?;
                        let mut options = AttentionOptions::new().causal(true);
                        options.limit = limit;
                        if windowed {
                            options = options.window(window);
                        }
                        let shape: &[usize] = match sink {
                            1 => &[heads],
                            _ => &[2, heads, length],
                        };
                        if sink > 0 {
                            let sink = nn::affine(&random(shape, dtype, 4, device)?, 3.0, 0.0)?;
                            options = options.sink(sink);
                        }
                        if distances > 0 {
                            let shape = [2, heads, length, distances];
                            options = options.bias(random(&shape, dtype, 5, device)?);
                        }
                        if chosen {
                            options = options.chosen(some(&[length, key_length / 4], device)?, 4);
                        }
                        nn::attention(&q, &k, &v, &options)
                    },
                ));
            }
        }
        // Values that are the first part of the keys, as in latent attention
        compare("attention", dtype, tolerance(dtype), "part", |device| {
            let q = random(&[1, 4, 30, 192], dtype, 1, device)?;
            let k = random(&[1, 1, 200, 192], dtype, 2, device)?;
            let options = AttentionOptions::new().causal(true);
            nn::attention(&q, &k, &k.slice(3, 0..128)?, &options)
        });
    }
    check_all_ran("attention", &ran);
}

#[test]
fn attention_with_pages() {
    let mut ran = Vec::new();
    for (page_length, dim, heads) in [
        (16, 64, 16),
        (64, 128, 4),
        (7, 80, 6),
        (256, 40, 4),
        (128, 192, 2),
        (64, 512, 8),
    ] {
        // How many positions are cached and how many are new
        let mut random_sizes = Random::new(5);
        let mut lengths = vec![(0, 200), (300, 1), (0, 0), (1000, 1), (64, 64), (5, 130)];
        lengths.extend((0..40).map(|_| (random_sizes.below(300), 1)));
        lengths.push((10, 0));
        let count = |length: usize| length.div_ceil(page_length);
        let total: usize = lengths.iter().map(|(a, b)| count(a + b)).sum();
        // Give out the pages in a mixed order.
        let mut free: Vec<usize> = (0..total).collect();
        for i in 0..total {
            free.swap(i, random_sizes.below(total));
        }
        let sequences: Vec<Sequence> = lengths
            .iter()
            .enumerate()
            .map(|(i, &(cached, new))| Sequence {
                pages: free.split_off(free.len() - count(cached + new)),
                cached,
                new,
                state: 0,
                sees_ahead: i % 2 == 1,
            })
            .collect();
        for dtype in FLOATS {
            for (window, limit, distances, blocks) in [
                (None, None, 0, 0),
                (Some(100), None, 0, 0),
                (None, Some(0.7), 0, 0),
                (Some(100), None, 100, 0),
                (None, None, 70, 0),
                (None, None, 0, 250),
                (Some(100), None, 0, 20),
            ] {
                let label = format!(
                    "pages of {page_length}, {heads}/2 heads of {dim}, {window:?}, {limit:?}, \
                     {distances} distances, {blocks} blocks"
                );
                ran.extend(compare(
                    "attention",
                    dtype,
                    tolerance(dtype),
                    &label,
                    |device| {
                        let pages = Pages::new(page_length, &sequences, device)?;
                        let new = pages.positions().len();
                        let shape = [1, 2, total * page_length, dim];
                        let k = random(&shape, dtype, 1, device)?;
                        let v = random(&shape, dtype, 2, device)?;
                        let fresh = random(&[1, new, 2, dim], dtype, 3, device)?.transpose(1, 2)?;
                        k.index_copy(2, pages.slots(), &fresh)?;
                        let q = random(&[1, heads, new, dim], dtype, 4, device)?;
                        let sink = random(&[heads], dtype, 5, device)?;
                        let mut options =
                            AttentionOptions::new().causal(true).pages(pages).sink(sink);
                        options.window = window;
                        options.limit = limit;
                        if distances > 0 {
                            let shape = [1, heads, new, distances];
                            options = options.bias(random(&shape, dtype, 6, device)?);
                        }
                        if blocks > 0 {
                            options = options.chosen(some(&[new, blocks], device)?, 4);
                        }
                        nn::attention(&q, &k, &v, &options)
                    },
                ));
            }
        }
    }
    check_all_ran("attention", &ran);
}

/// Sequences with these many cached and new positions, and states in a mixed order.
/// There is room for 3 more states.
fn with_states(lengths: &[(usize, usize)], device: &Device) -> Result<Pages> {
    let slots = lengths.len() + 3;
    let sequences: Vec<Sequence> = lengths
        .iter()
        .enumerate()
        .map(|(i, &(cached, new))| Sequence {
            pages: vec![0],
            cached,
            new,
            state: slots - 1 - i,
            sees_ahead: false,
        })
        .collect();
    Pages::new(1000, &sequences, device)
}

/// The result, and what is in the state after it, as one row.
fn both(result: &Tensor, state: &Tensor) -> Result<Tensor> {
    let row = |x: &Tensor| x.reshape([x.len()])?.cast(DType::F32);
    nn::cat(&[&row(result)?, &row(state)?], 0)
}

const LENGTHS: [(usize, usize); 8] = [
    (0, 1),
    (7, 1),
    (0, 0),
    (0, 70),
    (3, 2),
    (100, 0),
    (1, 33),
    (0, 2),
];

#[test]
fn causal_conv1d() {
    let count = LENGTHS.iter().map(|(_, new)| new).sum();
    for dtype in FLOATS {
        let sizes = [(4, 128), (4, 100), (1, 16), (2, 3), (7, 5000)];
        for ((size, channels), silu) in sizes.into_iter().flat_map(|s| [(s, false), (s, true)]) {
            let label = format!("{size} positions, {channels} channels, silu {silu}");
            compare("causal_conv1d", dtype, tolerance(dtype), &label, |device| {
                let x = random(&[count, channels + 24], dtype, 1, device)?;
                let x = x.slice(1, 0..channels)?;
                let weight = random(&[size, channels], dtype, 2, device)?;
                let slots = LENGTHS.len() + 3;
                let state = random(&[slots, size - 1, channels], dtype, 3, device)?;
                let pages = with_states(&LENGTHS, device)?;
                let run = [nn::causal_conv1d, nn::causal_conv1d_silu][usize::from(silu)];
                both(&run(&x, &weight, &state, &pages)?, &state)
            });
        }
    }
}

#[test]
fn linear_attention() {
    type Run = fn([&Tensor; 5], &Tensor, &Pages) -> Result<Tensor>;
    let gated_delta: Run =
        |[q, k, v, decay, rate], state, pages| nn::gated_delta(q, k, v, decay, rate, state, pages);
    let selective_scan: Run = |[q, k, v, decay, rate], state, pages| {
        nn::selective_scan(q, k, v, decay, rate, state, pages)
    };
    let count = LENGTHS.iter().map(|(_, new)| new).sum();
    for (name, run, fades_each) in [
        ("gated_delta", gated_delta, false),
        ("gated_delta", gated_delta, true),
        ("selective_scan", selective_scan, false),
    ] {
        let mut ran = Vec::new();
        for (dtype, sizes) in FLOATS.into_iter().flat_map(|dtype| {
            let sizes = [
                [8, 8, 128, 128],
                [6, 2, 128, 40],
                [4, 1, 256, 64],
                [2, 2, 160, 33],
                [4, 2, 32, 32],
                [2, 1, 96, 65],
                [2, 1, 24, 100],
                [1, 1, 200, 7],
            ];
            sizes.map(|sizes| (dtype, sizes))
        }) {
            let [heads, key_heads, dim, value_dim] = sizes;
            let label = format!(
                "{heads} heads, {key_heads} for keys, {dim} to {value_dim}, each {fades_each}"
            );
            let limit = tolerance(dtype);
            for state_type in [DType::F32, DType::F16] {
                let limit = limit.max(tolerance(state_type));
                ran.extend(compare(name, dtype, limit, &label, |device| {
                    // Queries, keys and values are often parts of one tensor.
                    let wide = random(&[count, key_heads, 2 * dim], dtype, 1, device)?;
                    let q = wide.slice(2, 0..dim)?;
                    let k = wide.slice(2, dim..2 * dim)?;
                    let v = random(&[count, heads, value_dim], dtype, 2, device)?;
                    let share = |shape: &[usize], seed| {
                        let x = random(shape, DType::F32, seed, device)?;
                        nn::sigmoid(&nn::affine(&x, 1.0, 1.0)?)
                    };
                    let decay = &[count, heads, dim][..if fades_each { 3 } else { 2 }];
                    let slots = LENGTHS.len() + 3;
                    let state = [slots, heads, dim, value_dim];
                    let state = random(&state, state_type, 5, device)?;
                    let pages = with_states(&LENGTHS, device)?;
                    let inputs = [&q, &k, &v, &share(decay, 3)?, &share(&[count, heads], 4)?];
                    let y = run(inputs, &state, &pages)?;
                    both(&y, &state)
                }));
            }
        }
        check_all_ran(name, &ran);
    }
}

#[test]
fn selective_scan_each() {
    let count = LENGTHS.iter().map(|(_, new)| new).sum();
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for (heads, dim) in [(5120, 16), (100, 128), (32, 7), (1, 1), (33, 16)] {
            for state_type in [DType::F32, DType::F16] {
                let label = format!("{heads} heads, {dim} values");
                let limit = tolerance(dtype).max(tolerance(state_type));
                ran.extend(compare(
                    "selective_scan_each",
                    dtype,
                    limit,
                    &label,
                    |device| {
                        let wide = random(&[count, 2 * dim], dtype, 1, device)?;
                        let (q, k) = (wide.slice(1, 0..dim)?, wide.slice(1, dim..2 * dim)?);
                        let v = random(&[count, heads + 8], dtype, 2, device)?;
                        let v = v.slice(1, 0..heads)?;
                        let positive = |shape: [usize; 2], seed| {
                            nn::sigmoid(&random(&shape, DType::F32, seed, device)?)
                        };
                        let speed = nn::affine(&positive([heads, dim], 3)?, -2.0, 0.0)?;
                        let rate = positive([count, heads], 4)?;
                        let slots = LENGTHS.len() + 3;
                        let state = random(&[slots, heads, dim], state_type, 5, device)?;
                        let pages = with_states(&LENGTHS, device)?;
                        let y = nn::selective_scan_each(&q, &k, &v, &speed, &rate, &state, &pages)?;
                        both(&y, &state)
                    },
                ));
            }
        }
    }
    check_all_ran("selective_scan_each", &ran);
}

#[test]
fn long_rows() {
    for dtype in FLOATS {
        let limit = tolerance(dtype);
        for (rows, size) in [(1, 2048), (2, 2049), (3, 5000), (2, 70_000)] {
            let label = format!("{rows} x {size}");
            for descending in [false, true] {
                compare("argsort", dtype, 0.0, &label, |device| {
                    nn::argsort(&random(&[rows, size], dtype, 1, device)?, descending)
                });
            }
            compare("sum", dtype, limit, &label, |device| {
                nn::sum(&random(&[size, 33 * rows], dtype, 1, device)?, 0)
            });
        }
    }
}

#[test]
fn many_of_the_largest() {
    // Few come from `top_k` itself, and many from sorting. The last one does not fit
    // into one sort.
    for (rows, size) in [
        (1, 300),
        (5, 512),
        (70, 60),
        (3, 20_000),
        (2, 33_333),
        (1, 128_256),
        (100, 70_000),
    ] {
        for count in [1, 4, 5, 49, 200, size] {
            if count > size || (count > 200 && rows == 100) {
                continue;
            }
            let label = format!("{count} of {rows} x {size}");
            for dtype in [DType::F32, DType::BF16] {
                // Two dimensions become one row.
                let shape = [1, rows, size];
                let run = |device: &Device| nn::top_k(&random(&shape, dtype, 1, device)?, count);
                compare("top_k values", dtype, 0.0, &label, |device| {
                    Ok(run(device)?.0)
                });
                compare("top_k positions", dtype, 0.0, &label, |device| {
                    Ok(run(device)?.1)
                });
            }
        }
    }
}

/// These run as one kernel if the sizes allow it, and one after the other on the CPU.
#[test]
fn joined() {
    for dtype in FLOATS {
        // Rounding between the steps adds up.
        let limit = 4.0 * tolerance(dtype);
        let check = |name: &str, run: &dyn Fn(&Device) -> Result<Tensor>| {
            compare(name, dtype, limit, name, run);
        };
        for [rows, dim] in [[1, 8], [3, 100], [1, 128], [40, 2560], [2, 7000]] {
            for weight_type in [dtype, DType::F32] {
                let norm = |device: &Device| -> Result<_> {
                    Ok(RmsNorm::new(random(&[dim], weight_type, 3, device)?, 1e-5))
                };
                check(&format!("add_rms_norm {rows} x {dim}"), &|device| {
                    let a = random(&[rows, dim], dtype, 1, device)?;
                    let b = random(&[rows, dim], dtype, 2, device)?;
                    let (sum, out) = nn::add_rms_norm(&a, &b, &norm(device)?)?;
                    both(&sum, &out)
                });
                check(&format!("gated_rms_norm {rows} x 3 x {dim}"), &|device| {
                    let x = random(&[rows, 3, dim], dtype, 1, device)?;
                    // The gates are next to something else.
                    let all = random(&[rows, 3 * dim + 16], dtype, 2, device)?;
                    let gate = all.slice(1, 16..3 * dim + 16)?.reshape([rows, 3, dim])?;
                    nn::gated_rms_norm(&gate, &x, &norm(device)?)
                });
            }
            check(&format!("add_gated {rows} x {dim}"), &|device| {
                let x = random(&[rows, dim], dtype, 1, device)?;
                let y = random(&[rows, dim], dtype, 2, device)?;
                nn::add_gated(&x, &y, &random(&[rows, 1], dtype, 3, device)?)
            });
            check(&format!("gated_delta_rates {rows} x {dim}"), &|device| {
                let all = random(&[rows, 2 * dim], dtype, 1, device)?;
                let (learn, forget) = (all.slice(1, 0..dim)?, all.slice(1, dim..2 * dim)?);
                let bias = random(&[dim], DType::F32, 2, device)?;
                let scale = nn::affine(&random(&[dim], DType::F32, 3, device)?, 0.1, -0.5)?;
                let (decay, rate) = nn::gated_delta_rates(&learn, &forget, &bias, &scale)?;
                both(&decay, &rate)
            });
            for count in [1, 7, 8, 90] {
                if count <= dim {
                    check(
                        &format!("top_k_softmax {count} of {rows} x {dim}"),
                        &|device| {
                            let x = random(&[rows, dim], dtype, 1, device)?;
                            let (shares, positions) = nn::top_k_softmax(&x, count)?;
                            both(&shares, &positions)
                        },
                    );
                }
            }
        }
    }
}

/// New rows for a cache, as slices of one tensor like most models have them.
#[test]
fn heads_for_a_cache() {
    for dtype in FLOATS {
        let sizes = [
            (16, 2, 256, 64),
            (32, 8, 128, 128),
            (3, 3, 48, 48),
            (4, 1, 64, 40),
        ];
        // Some models turn only the first values of each row.
        for (heads, key_heads, dim, turning) in sizes {
            // The last one needs more blocks than most kernels ever get.
            let long = if (dtype, dim) == (DType::BF16, 48) {
                60_000
            } else {
                37
            };
            for (length, norm_type) in [(1, None), (1, Some(DType::F32)), (long, Some(dtype))] {
                let label = format!("{length} x {heads} heads of {dim}, norm {norm_type:?}");
                let limit = 4.0 * tolerance(dtype);
                compare("store_heads", dtype, limit, &label, |device| {
                    let all = heads + 2 * key_heads;
                    let all = random(&[1, length, all, dim], dtype, 1, device)?;
                    let part = |start, count| -> Result<Tensor> {
                        all.slice(2, start..start + count)?.transpose(1, 2)
                    };
                    let norm = |seed, dtype| -> Result<_> {
                        Ok(RmsNorm::new(random(&[dim], dtype, seed, device)?, 1e-6))
                    };
                    let norms = norm_type
                        .map(|dtype| -> Result<_> { Ok((norm(2, dtype)?, norm(3, dtype)?)) });
                    let norms = norms.transpose()?;
                    let numbers = |step: i32, first: i32| {
                        let all: Vec<_> = (0..length as i32).map(|i| first + step * i).collect();
                        Tensor::from_slice(&all, [length], device)
                    };
                    let room = length + 13;
                    let cache = |seed| random(&[1, key_heads, room, dim], dtype, seed, device);
                    let (keys, values) = (cache(4)?, cache(5)?);
                    let new = nn::NewHeads {
                        query: &part(0, heads)?,
                        key: &part(heads, key_heads)?,
                        value: &part(heads + key_heads, key_heads)?,
                        norms: norms.as_ref().map(|(query, key)| (query, key)),
                        positions: &numbers(1, 20)?,
                        frequencies: &nn::rope_frequencies(turning, 1e4, device)?,
                        slots: &numbers(-1, length as i32 + 8)?,
                    };
                    let query = nn::store_heads(new, &keys, &values)?;
                    both(&both(&query, &keys)?, &values)
                });
            }
        }
    }
}

/// Few values have a kernel of their own, which must handle equal and missing ones, too.
#[test]
fn equal_and_missing_values() {
    const NAN: f32 = f32::NAN;
    let row = [2.0, NAN, 3.0, 2.0, 3.0, NAN, -1.0, 2.0, f32::NEG_INFINITY];
    let run = |device: &Device, count| nn::top_k(&Tensor::from_slice(&row, [1, 9], device)?, count);
    for count in [1, 2, 5, 7, 9] {
        compare(
            "top_k",
            DType::F32,
            0.0,
            &format!("{count} of 9"),
            |device| {
                let (values, positions) = run(device, count)?;
                // NaN is not equal to itself, so it becomes another number.
                let missing = nn::sub(&values, &values)?.to_vec::<f32>()?;
                let values = values.to_vec::<f32>()?;
                let values = values.iter().zip(missing);
                let values =
                    values.map(|(&x, gap)| if gap.is_nan() && x.is_nan() { 99.0 } else { x });
                let values: Vec<_> = values.collect();
                let positions = positions.to_vec::<i32>()?;
                let all: Vec<_> = positions.iter().map(|&x| x as f32).chain(values).collect();
                Tensor::from_slice(&all, [all.len()], device)
            },
        );
    }
}

#[test]
fn everything_else() {
    for dtype in FLOATS {
        let limit = tolerance(dtype);
        for shape in [[1, 1, 1, 2], [2, 3, 5, 8], [1, 4, 33, 64], [3, 1, 2, 3000]] {
            let check = |name: &str, run: &dyn Fn(&Tensor) -> Result<Tensor>| {
                compare(name, dtype, limit, &format!("{name} {shape:?}"), |device| {
                    run(&random(&shape, dtype, 1, device)?)
                });
            };
            let dim = shape[3];
            check("softmax", &nn::softmax);
            check("round_rows", &nn::round_rows);
            if dim.is_multiple_of(16) {
                check("round_nvfp4", &nn::round_nvfp4);
            }
            check("argmax", &nn::argmax);
            check("add", &|x| nn::add(x, &x.slice(2, 0..1)?));
            check("mul", &|x| {
                nn::mul(&x.transpose(1, 2)?, &x.transpose(1, 2)?)
            });
            check("swiglu", &|x| nn::swiglu(x, x));
            check("glu", &|x| nn::glu(x, &x.slice(3, 0..1)?));
            check("swiglu_with", &|x| {
                let options = nn::SwigluOptions {
                    alpha: 1.7,
                    beta: 1.0,
                    limit: 0.9,
                };
                nn::swiglu_with(x, &nn::affine(x, -1.5, 0.1)?, options)
            });
            check("weighted_sum", &|x| {
                let [count, each] = [shape[0] * shape[1], shape[2]];
                let weights = random(&[count, each], DType::F32, 2, x.device())?;
                nn::weighted_sum(&x.reshape([count, each, dim])?, &weights)
            });
            check("copy", &|x| x.transpose(1, 3)?.reshape([x.len()]));
            check("top_k values", &|x| Ok(nn::top_k(x, dim.min(20))?.0));
            check("top_k positions", &|x| Ok(nn::top_k(x, dim.min(20))?.1));
            check("gather", &|x| {
                let (_, indices) = nn::top_k(x, 2)?;
                nn::gather(x, &indices)
            });
            for weight in FLOATS {
                check("rms_norm", &|x| {
                    nn::rms_norm(x, Some(&random(&[dim], weight, 2, x.device())?), 1e-6)
                });
            }
            for (name, operation) in UNARY {
                check(name, &operation);
            }
            check("clamp", &|x| nn::clamp(x, -0.5, 1.0));
            check("affine", &|x| nn::affine(x, 3.0, -0.5));
            check("sub", &|x| nn::sub(x, &x.slice(3, 0..1)?));
            check("div", &|x| nn::div(x, &nn::exp(x)?));
            check("masked_fill", &|x| {
                let mask = nn::relu(&x.slice(1, 0..1)?)?.cast(DType::Bool)?;
                nn::masked_fill(&x.transpose(0, 1)?, &mask.transpose(0, 1)?, 9.0)
            });
            for at in 0..4 {
                check("sum", &|x| nn::sum(x, at));
                check("mean", &|x| nn::mean(&x.transpose(1, 3)?, at));
                check("max", &|x| nn::max(x, at));
                check("cat", &|x| nn::cat(&[x, x, x], at));
            }
            check("layer_norm", &|x| {
                let weight = random(&[dim], dtype, 2, x.device())?;
                nn::layer_norm(x, Some(&weight), Some(&weight), 1e-6)
            });
            check("rms_norm without weight", &|x| nn::rms_norm(x, None, 1e-6));
            check("argsort", &|x| nn::argsort(x, false));
            check("argsort descending", &|x| nn::argsort(x, true));
            check("argsort of I32", &|x| {
                // Many equal values
                nn::argsort(&nn::affine(x, 5.0, 0.0)?.cast(DType::I32)?, true)
            });
            check("rope", &|x| {
                let positions: Vec<i32> = (0..(shape[0] * shape[2]) as i32).collect();
                let positions = Tensor::from_slice(&positions, [shape[0], shape[2]], x.device())?;
                nn::rope(x, &positions, &nn::rope_frequencies(dim, 1e4, x.device())?)
            });
            check("rope on parts", &|x| {
                let positions: Vec<i32> = (5..5 + shape[1] as i32).collect();
                let positions = Tensor::from_slice(&positions, [shape[1]], x.device())?;
                let few = nn::rope_frequencies(dim.div_ceil(4) * 2, 1e4, x.device())?;
                nn::rope_interleaved(&x.transpose(1, 2)?, &positions, &few)
            });
            check("rope in directions", &|x| {
                let positions: Vec<i32> = (0..3 * shape[2] as i32).map(|i| i * 7 % 31).collect();
                let positions = Tensor::from_slice(&positions, [3, shape[2]], x.device())?;
                let speeds = nn::rope_frequencies(dim, 1e4, x.device())?.to_vec::<f32>()?;
                let own = |i: usize| if i / speeds.len() == i % 3 { 1.0 } else { 0.0 };
                let speeds: Vec<_> = (0..3 * speeds.len())
                    .map(|i| speeds[i % speeds.len()] * own(i))
                    .collect();
                let speeds = Tensor::from_slice(&speeds, [3, dim / 2], x.device())?;
                nn::rope(x, &positions, &speeds)
            });
            check("embedding", &|x| {
                let table = x.reshape([shape[0] * shape[1] * shape[2], dim])?;
                let ids: Vec<i32> = (0..table.shape()[0] as i32).rev().collect();
                nn::embedding(&Tensor::from_slice(&ids, [ids.len()], x.device())?, &table)
            });
        }
    }
}
