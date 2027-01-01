//! Times each kernel of the first GPU: `cargo bench --features cuda`.
//!
//! Add `-- attention` to time only operations with that name.

use std::time::Instant;

use nn::{
    AttentionOptions, DType, Device, Format, KernelPolicy, Pages, Quantized, Result, Sequence,
    Tensor, Weight,
};

fn main() -> Result<()> {
    let device = Device::best();
    println!("{device}: {}\n", device.name());
    for (count, rows, dim) in [(1, 4096, 4096), (512, 4096, 4096), (2048, 16384, 4096)] {
        let label = format!("{count} x {dim} to {rows}");
        time(&device, "linear", &label, |device| {
            let x = Tensor::zeros([count, dim], DType::BF16, device)?;
            let weight = Tensor::zeros([rows, dim], DType::BF16, device)?;
            Ok(move || nn::linear(&x, &weight, None))
        })?;
    }
    for (name, format, block) in [
        ("FP8", Format::F8E4M3, [128, 128]),
        ("4-bit", Format::I4, [1, 128]),
    ] {
        for count in [1, 8, 32, 64, 128, 256, 512, 2048] {
            let label = format!("{count} x 4096 to 4096, {name}");
            time(&device, "linear", &label, |device| {
                let x = Tensor::zeros([count, 4096], DType::BF16, device)?;
                let (dtype, size) = match format {
                    Format::I4 => (DType::U8, 2048),
                    _ => (DType::F8E4M3, 4096),
                };
                let codes = Tensor::zeros([4096, size], dtype, device)?;
                let shape = [4096 / block[0], 4096 / block[1]];
                let scales = Tensor::zeros(shape, DType::F32, device)?;
                let weight = Quantized::new(format, codes, scales, block)?;
                Ok(move || nn::linear(&x, &weight, None))
            })?;
        }
    }
    // The experts of Qwen3-30B-A3B and of gpt-oss-20b
    for (matrices, rows, dim) in [(128, 768, 2048), (32, 5760, 2880)] {
        for (name, format) in [("BF16", None), ("4-bit", Some(Format::F4E2M1))] {
            for count in [8, 64, 256, 512, 1024, 4096] {
                let label = format!("{count} x {dim} to {matrices} x {rows}, {name}");
                time(&device, "grouped_linear", &label, |device| {
                    let x = Tensor::zeros([count, dim], DType::BF16, device)?;
                    let groups: Vec<i32> = (0..count).map(|i| (i * 37 % matrices) as i32).collect();
                    let groups = Tensor::from_slice(&groups, [count], device)?;
                    let weight: Weight = if let Some(format) = format {
                        let codes = Tensor::zeros([matrices, rows, dim / 2], DType::U8, device)?;
                        let scales = Tensor::zeros([matrices, rows, dim / 32], DType::F32, device)?;
                        Quantized::new(format, codes, scales, [1, 32])?.into()
                    } else {
                        Tensor::zeros([matrices, rows, dim], DType::BF16, device)?.into()
                    };
                    Ok(move || nn::grouped_linear(&x, &weight, None, &groups))
                })?;
            }
        }
    }
    for (length, key_length) in [(1, 4096), (512, 512), (4096, 4096)] {
        let label = format!("{length} tokens, {key_length} keys");
        time(&device, "attention", &label, |device| {
            let q = Tensor::zeros([1, 32, length, 128], DType::BF16, device)?;
            let k = Tensor::zeros([1, 32, key_length, 128], DType::BF16, device)?;
            let v = Tensor::zeros([1, 32, key_length, 128], DType::BF16, device)?;
            let options = AttentionOptions::new().causal(true);
            Ok(move || nn::attention(&q, &k, &v, &options))
        })?;
    }
    for (sequences, cached, new) in [(64, 1000, 1), (8, 0usize, 512)] {
        let label = format!("{sequences} of {cached} + {new} tokens");
        time(&device, "attention", &label, |device| {
            let pages = (cached + new).div_ceil(64);
            let list: Vec<Sequence> = (0..sequences)
                .map(|i| Sequence {
                    pages: (i * pages..(i + 1) * pages).collect(),
                    cached,
                    new,
                    state: i,
                    ..Default::default()
                })
                .collect();
            let shape = [1, 8, sequences * pages * 64, 128];
            let k = Tensor::zeros(shape, DType::BF16, device)?;
            let v = Tensor::zeros(shape, DType::BF16, device)?;
            let q = Tensor::zeros([1, 32, sequences * new, 128], DType::BF16, device)?;
            let pages = Pages::new(64, &list, device)?;
            let options = AttentionOptions::new().causal(true).pages(pages);
            Ok(move || nn::attention(&q, &k, &v, &options))
        })?;
    }
    for (sequences, new) in [(1, 1), (64, 1), (1, 4096), (8, 512)] {
        let label = format!("{sequences} of {new} tokens");
        let list: Vec<Sequence> = (0..sequences)
            .map(|state| Sequence {
                pages: vec![0],
                cached: 1,
                new,
                state,
                ..Default::default()
            })
            .collect();
        let (pages, count) = (Pages::new(8192, &list, &device)?, sequences * new);
        time(&device, "causal_conv1d", &label, |device| {
            let x = Tensor::zeros([count, 8192], DType::BF16, device)?;
            let weight = Tensor::zeros([4, 8192], DType::BF16, device)?;
            let state = Tensor::zeros([sequences, 3, 8192], DType::BF16, device)?;
            let pages = pages.clone();
            Ok(move || nn::causal_conv1d(&x, &weight, &state, &pages))
        })?;
        time(&device, "gated_delta", &label, |device| {
            let k = Tensor::zeros([count, 16, 128], DType::BF16, device)?;
            let v = Tensor::zeros([count, 32, 128], DType::BF16, device)?;
            let rate = Tensor::zeros([count, 32], DType::F32, device)?;
            let state = Tensor::zeros([sequences, 32, 128, 128], DType::F16, device)?;
            let pages = pages.clone();
            Ok(move || nn::gated_delta(&k, &k, &v, &rate, &rate, &state, &pages))
        })?;
        time(&device, "selective_scan", &label, |device| {
            let k = Tensor::zeros([count, 1, 128], DType::BF16, device)?;
            let v = Tensor::zeros([count, 64, 64], DType::BF16, device)?;
            let rate = Tensor::zeros([count, 64], DType::F32, device)?;
            let state = Tensor::zeros([sequences, 64, 128, 64], DType::F32, device)?;
            let pages = pages.clone();
            Ok(move || nn::selective_scan(&k, &k, &v, &rate, &rate, &state, &pages))
        })?;
    }
    for rows in [1, 32] {
        let label = format!("{rows} x 131072");
        time(&device, "argsort", &label, |device| {
            // Different values in no particular order
            let values: Vec<i32> = (0..rows * 131_072).map(|i| i * 7919 % 131_071).collect();
            let shape = [rows as usize, 131_072];
            let x = Tensor::from_slice(&values, shape, device)?.cast(DType::F32)?;
            Ok(move || nn::argsort(&x, true))
        })?;
    }
    type Simple = fn(&Tensor) -> Result<Tensor>;
    let simple: [(&str, Simple); 6] = [
        ("gelu", nn::gelu),
        ("softmax", nn::softmax),
        ("rms_norm", |x| nn::rms_norm(x, None, 1e-6)),
        ("layer_norm", |x| nn::layer_norm(x, None, None, 1e-6)),
        ("sum over rows", |x| nn::sum(x, 0)),
        ("sum over columns", |x| nn::sum(x, 1)),
    ];
    for (name, run) in simple {
        time(&device, name, "4096 x 4096", |device| {
            let x = Tensor::zeros([4096, 4096], DType::BF16, device)?;
            Ok(move || run(&x))
        })?;
    }
    Ok(())
}

/// Prints the best of several runs for each kernel.
fn time<F: Fn() -> Result<Tensor>>(
    device: &Device,
    operation: &str,
    label: &str,
    prepare: impl Fn(&Device) -> Result<F>,
) -> Result<()> {
    let wanted = std::env::args().nth(1).filter(|arg| !arg.starts_with("--"));
    if wanted.is_some_and(|wanted| !operation.contains(&wanted)) {
        return Ok(());
    }
    let kernels = nn::kernels(device).into_iter();
    let mut names: Vec<_> = kernels
        .filter(|kernel| kernel.operation == operation && kernel.available)
        .map(|kernel| kernel.name)
        .collect();
    if names.is_empty() {
        names.push("portable");
    }
    for name in names {
        let device = device.with_kernels(KernelPolicy::Named(name));
        let run = prepare(&device)?;
        run()?;
        device.synchronize()?;
        let started = Instant::now();
        let mut best = f64::INFINITY;
        while started.elapsed().as_secs_f64() < 0.5 {
            // Several at once, because waiting for the GPU takes time too.
            let start = Instant::now();
            for _ in 0..10 {
                run()?;
            }
            device.synchronize()?;
            best = best.min(start.elapsed().as_secs_f64() / 10.0);
        }
        println!(
            "{operation:<16} {label:<36} {:<12} {:>9.3} ms",
            name,
            best * 1e3
        );
    }
    Ok(())
}
