//! Every GPU kernel must give the same answers as the CPU.

mod common;

use common::{Random, close, gpu};
use nn::{AttentionOptions, DType, Device, KernelPolicy, Result, Tensor};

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
        [1, 2, 2, 20, 70, 80],
        [1, 2, 2, 20, 70, 160],
        [1, 2, 2, 20, 70, 192],
        [1, 2, 2, 10, 20, 48],
        [1, 3, 3, 10, 20, 7],
        // Few rows and many keys, which some kernels split into parts.
        [1, 4, 2, 1, 2049, 128],
        [2, 2, 1, 3, 1500, 64],
        [1, 2, 2, 130, 1000, 256],
    ];
    let mut ran = Vec::new();
    for dtype in FLOATS {
        for [batch, heads, key_heads, length, key_length, dim] in sizes {
            for (causal, masked) in [(false, false), (true, false), (false, true), (true, true)] {
                let label = format!(
                    "attention {batch}x{heads}/{key_heads}x{length}/{key_length}x{dim}, \
                     causal {causal}, mask {masked}"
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
                        if masked {
                            let mut random = Random::new(4);
                            let mask: Vec<bool> = (0..batch * length * key_length)
                                .map(|_| random.below(3) > 0)
                                .collect();
                            let shape = [batch, 1, length, key_length];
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
            check("silu", &nn::silu);
            check("softmax", &nn::softmax);
            check("argmax", &nn::argmax);
            check("add", &|x| nn::add(x, &x.slice(2, 0..1)?));
            check("mul", &|x| {
                nn::mul(&x.transpose(1, 2)?, &x.transpose(1, 2)?)
            });
            check("swiglu", &|x| nn::swiglu(x, x));
            check("copy", &|x| x.transpose(1, 3)?.reshape([x.len()]));
            check("top_k values", &|x| Ok(nn::top_k(x, dim.min(20))?.0));
            check("top_k positions", &|x| Ok(nn::top_k(x, dim.min(20))?.1));
            check("gather", &|x| {
                let (_, indices) = nn::top_k(x, 2)?;
                nn::gather(x, &indices)
            });
            for weight in FLOATS {
                check("rms_norm", &|x| {
                    nn::rms_norm(x, &random(&[dim], weight, 2, x.device())?, 1e-6)
                });
            }
            check("rope", &|x| {
                let positions: Vec<i32> = (0..(shape[0] * shape[2]) as i32).collect();
                let positions = Tensor::from_slice(&positions, [shape[0], shape[2]], x.device())?;
                nn::rope(x, &positions, &nn::rope_frequencies(dim, 1e4, x.device())?)
            });
            check("embedding", &|x| {
                let table = x.reshape([shape[0] * shape[1] * shape[2], dim])?;
                let ids: Vec<i32> = (0..table.shape()[0] as i32).rev().collect();
                nn::embedding(&Tensor::from_slice(&ids, [ids.len()], x.device())?, &table)
            });
        }
    }
}
