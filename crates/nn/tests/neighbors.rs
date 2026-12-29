//! A GPU has fast kernels for sizes and addresses that are a multiple of 16 bytes,
//! and slower ones for all others. Both have to agree with the CPU.

mod common;

use common::Random;
use nn::{DType, Device, Result, Tensor, rms_norm};

/// Runs `f` for many sizes, types and starts, on a GPU and on the CPU.
fn compare(limit: f32, f: impl Fn(&Tensor) -> Result<Tensor>) {
    for device in common::devices() {
        if device == Device::cpu() {
            continue;
        }
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for (dim, start) in [
                (128, 0),
                (1024, 0),
                (128, 4),
                (256, 128),
                (40, 0),
                (36, 0),
                (2, 2),
            ] {
                let values = Random::new(5).floats(4 * 6 * (dim + start));
                let run = |device: &Device| {
                    let x = Tensor::from_slice(&values, [4, 6, dim + start], device)?;
                    let y = f(&x.cast(dtype)?.slice(2, start..start + dim)?)?;
                    y.cast(DType::F32)?.to_vec::<f32>()
                };
                let (got, expected) = (run(&device).unwrap(), run(&Device::cpu()).unwrap());
                assert_eq!(got.len(), expected.len());
                for (i, (got, expected)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        (got - expected).abs() <= limit * expected.abs().max(1.0),
                        "{got}, not {expected}, at {i} of {dim} from {start} in {dtype:?}"
                    );
                }
            }
        }
    }
}

/// Differences in the last bits of `BF16`
const CLOSE: f32 = 0.02;

#[test]
fn copies() {
    compare(0.0, |x| x.transpose(0, 1)?.reshape([x.len()]));
    compare(0.0, |x| x.transpose(1, 2)?.reshape([x.len()]));
    compare(0.0, |x| {
        let [rows, columns, dim] = [4, 6, x.shape()[2]];
        let target = Tensor::zeros([columns, 9, dim], x.dtype(), x.device())?;
        let places = Tensor::from_slice(&[7, 0, 3, 8], [rows], x.device())?;
        target.index_copy(1, &places, &x.transpose(0, 1)?)?;
        // The same with a target that has another order.
        let turned = Tensor::zeros([9, columns, dim], x.dtype(), x.device())?;
        turned
            .transpose(0, 1)?
            .index_copy(1, &places, &x.transpose(0, 1)?)?;
        nn::add(&target, &nn::affine(&turned.transpose(0, 1)?, 2.0, 0.0)?)
    });
}

#[test]
fn math() {
    compare(0.0, |x| nn::add(x, &x.slice(0, 1..2)?));
    compare(0.0, |x| {
        nn::add(&x.transpose(0, 1)?, &x.slice(1, 1..2)?.transpose(0, 1)?)
    });
    compare(0.0, |x| nn::mul(x, &x.slice(2, 1..2)?));
    compare(CLOSE, |x| nn::swiglu(x, &nn::affine(x, 0.5, 1.0)?));
    compare(CLOSE, nn::silu);
}

#[test]
fn rows() {
    compare(CLOSE, nn::softmax);
    compare(0.0, |x| nn::argmax(x)?.cast(DType::F32));
    compare(0.0, |x| nn::top_k(x, 2)?.1.cast(DType::F32));
    compare(0.0, |x| Ok(nn::top_k(x, 2)?.0));
    compare(CLOSE, |x| {
        let weight = x.slice(0, 1..2)?.slice(1, 0..1)?.reshape([x.shape()[2]])?;
        let y = rms_norm(x, Some(&weight), 1e-6)?;
        nn::layer_norm(&y, Some(&weight), Some(&weight), 1e-5)
    });
    // Rows that are not next to each other
    compare(CLOSE, |x| {
        rms_norm(&x.transpose(0, 1)?.slice(1, 1..3)?, None, 1e-6)
    });
}

#[test]
fn positions() {
    compare(CLOSE, |x| {
        let [batch, length, dim] = [4, 6, x.shape()[2]];
        let x = x.reshape([batch, length, 2, dim / 2])?.transpose(1, 2)?;
        let positions: Vec<i32> = (0..length as i32).map(|at| at * 3).collect();
        let positions = Tensor::from_slice(&positions, [length], x.device())?;
        let pairs = dim / 4;
        let frequencies: Vec<f32> = (0..pairs).map(|i| 0.9f32.powi(i as i32)).collect();
        let frequencies = Tensor::from_slice(&frequencies, [pairs], x.device())?;
        if pairs == 0 {
            return Ok(x);
        }
        nn::rope(&x, &positions, &frequencies)
    });
}
