//! One device, used from many threads at once, and without waiting for it.

mod common;

use common::{Random, devices};
use nn::{AttentionOptions, DType, Tensor};

#[test]
fn many_threads_share_a_device() {
    for device in devices() {
        // Different sizes, so that threads keep handing memory to each other.
        let run = |seed: u64| {
            let (length, dim) = (1 + seed as usize * 7, 64);
            let shape = [1, 2, length, dim];
            let values = Random::new(seed).floats(shape.iter().product());
            let x = Tensor::from_slice(&values, shape, &device)?.cast(DType::BF16)?;
            let options = AttentionOptions::new().causal(true);
            let y = nn::attention(&x, &x, &x, &options)?;
            let y = nn::softmax(&nn::add(&x, &nn::silu(&y)?)?)?;
            y.cast(DType::F32)?.to_vec::<f32>()
        };
        let expected: Vec<_> = (0..8).map(|seed| run(seed).unwrap()).collect();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for round in 0..40 {
                        let seed = round % 8;
                        assert_eq!(run(seed).unwrap(), expected[seed as usize], "{device}");
                    }
                });
            }
        });
    }
}

#[test]
fn work_continues_while_values_are_read() {
    for device in devices() {
        // Slow enough that the small copies below overtake it if they can.
        let size = if device == nn::Device::cpu() {
            64
        } else {
            2048
        };
        let values = Random::new(1).floats(size * size);
        let slow = Tensor::from_slice(&values, [size, size], &device).unwrap();
        let mut readings = Vec::new();
        for round in 0..200 {
            let busy = nn::matmul(&slow, &slow).unwrap();
            // The memory of both is used again in the next round.
            let x = Tensor::from_slice(&[round, round + 1], [2], &device).unwrap();
            let y = nn::cat(&[&x, &x], 0).unwrap();
            readings.push(y.start_read().unwrap());
            drop(busy);
        }
        assert!(readings[0].wait::<f32>().is_err());
        for (round, reading) in readings.iter().enumerate().rev() {
            let round = round as i32;
            let expected = [round, round + 1, round, round + 1];
            assert_eq!(reading.wait::<i32>().unwrap(), expected, "{device}");
            assert!(reading.is_done().unwrap());
        }
    }
}

#[test]
fn copies_of_any_size_arrive() {
    for device in devices() {
        for length in [0, 1, 255, 256, 257, 262_143, 262_144, 262_145, 1_000_000] {
            let values: Vec<i32> = (0..length).collect();
            let x = Tensor::from_slice(&values, [values.len()], &device).unwrap();
            assert_eq!(x.start_read().unwrap().wait::<i32>().unwrap(), values);
            assert_eq!(x.to_vec::<i32>().unwrap(), values);
        }
        if let Some(memory) = device.memory().unwrap() {
            assert!(0 < memory.free && memory.free <= memory.total);
        }
    }
}

#[test]
fn unused_memory_can_be_given_back() {
    const SIZE: usize = 1 << 29;
    for device in devices() {
        let large = Tensor::zeros([SIZE], DType::U8, &device).unwrap();
        device.synchronize().unwrap();
        let used = device.memory().unwrap();
        drop(large);
        device.release_memory().unwrap();
        if let (Some(used), Some(after)) = (used, device.memory().unwrap()) {
            // Other tests run at the same time, but they are small.
            assert!(after.free > used.free + SIZE / 2, "{used:?} {after:?}");
        }
    }
}
