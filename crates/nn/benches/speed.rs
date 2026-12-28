//! Times each kernel of the first GPU: `cargo bench --features cuda`.

use std::time::Instant;

use nn::{AttentionOptions, DType, Device, KernelPolicy, Result, Tensor};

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
    Ok(())
}

/// Prints the best of several runs for each kernel.
fn time<F: Fn() -> Result<Tensor>>(
    device: &Device,
    operation: &str,
    label: &str,
    prepare: impl Fn(&Device) -> Result<F>,
) -> Result<()> {
    for kernel in nn::kernels(device) {
        if kernel.operation != operation || !kernel.available {
            continue;
        }
        let device = device.with_kernels(KernelPolicy::Named(kernel.name));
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
            "{operation:<10} {label:<26} {:<12} {:>9.3} ms",
            kernel.name,
            best * 1e3
        );
    }
    Ok(())
}
