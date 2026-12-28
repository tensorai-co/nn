//! One device, used from many threads at once.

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
