//! Values on several devices: two CPUs, and two GPUs if there are any.

use nn::{DType, Device, Pages, Result, Sequence, Tensor, add, exp};

/// Pairs of different devices
fn pairs() -> Vec<[Device; 2]> {
    let mut pairs = vec![[Device::cpu(), "cpu:1".parse().unwrap()]];
    if Device::cuda_count() > 1 {
        let [a, b] = [0, 1].map(|index| Device::cuda(index).unwrap());
        pairs.push([a.clone(), b.clone()]);
        pairs.push([b, a.clone()]);
        pairs.push([a, Device::cpu()]);
    } else if std::env::var_os("NN_REQUIRE_GPUS").is_some() {
        panic!("there are no two GPUs");
    }
    pairs
}

#[test]
fn a_second_cpu_is_another_device() -> Result<()> {
    let other: Device = "cpu:1".parse()?;
    assert_ne!(other, Device::cpu());
    assert_eq!(other.to_string(), "cpu:1");
    let (a, b) = (
        Tensor::zeros([2], DType::F32, &other)?,
        Tensor::zeros([2], DType::F32, &Device::cpu())?,
    );
    assert!(add(&a, &b).is_err());
    assert!(add(&a.to_device(&Device::cpu())?, &b).is_ok());
    Ok(())
}

#[test]
fn values_move_between_devices() -> Result<()> {
    for [a, b] in pairs() {
        // Small ones, and some that are larger than what is copied without waiting.
        for length in [0, 1, 7, 4096, 3 << 20] {
            let values: Vec<f32> = (0..length).map(|i| i as f32).collect();
            let x = Tensor::from_slice(&values, [length], &a)?.to_device(&b)?;
            assert_eq!(x.device(), &b);
            assert_eq!(x.to_vec::<f32>()?, values, "{a} to {b}, {length}");
        }
        // A part, and turned around
        let x = Tensor::from_slice(&[1, 2, 3, 4, 5, 6], [2, 3], &a)?;
        let part = x.transpose(0, 1)?.slice(0, 1..3)?.to_device(&b)?;
        assert_eq!(
            (part.shape(), part.to_vec::<i32>()?),
            (&[2, 2][..], vec![2, 5, 3, 6])
        );
    }
    Ok(())
}

/// Each device starts with what the other one has just queued, and memory is used again at once.
#[test]
fn devices_wait_for_each_other() -> Result<()> {
    for [a, b] in pairs() {
        let length = 1 << 20;
        let mut x = Tensor::zeros([length], DType::F32, &a)?;
        let one =
            [&a, &b].map(|device| Tensor::from_slice(&vec![1.0_f32; length], [length], device));
        let [on_a, on_b] = one;
        let (on_a, on_b) = (on_a?, on_b?);
        for _ in 0..50 {
            let y = add(&x, &on_a)?.to_device(&b)?;
            // Something else takes the memory of `x` and of older copies.
            drop(exp(&on_a)?);
            drop(exp(&on_b)?);
            x = add(&y, &on_b)?.to_device(&a)?;
        }
        let values = x.to_vec::<f32>()?;
        assert!(values.iter().all(|&value| value == 100.0), "{a} and {b}");
    }
    Ok(())
}

#[test]
fn pages_move_between_devices() -> Result<()> {
    for [a, b] in pairs() {
        let sequences = [
            Sequence {
                pages: vec![2, 0],
                cached: 3,
                new: 2,
                ..Default::default()
            },
            Sequence {
                pages: vec![1],
                cached: 0,
                new: 1,
                state: 1,
                ..Default::default()
            },
        ];
        let pages = Pages::new(4, &sequences, &a)?;
        let moved = pages.to_device(&b)?;
        assert_eq!(moved.slots().device(), &b);
        assert_eq!(
            moved.slots().to_vec::<i32>()?,
            pages.slots().to_vec::<i32>()?
        );
        assert_eq!(moved.positions().to_vec::<i32>()?, [3, 4, 0]);
        assert_eq!(moved.sequences().len(), 2);
    }
    Ok(())
}
