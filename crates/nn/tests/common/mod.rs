#![allow(dead_code)] // each test file uses only some of this

use nn::Device;

/// The CPU, and the first GPU if there is one.
///
/// Set `NN_REQUIRE_GPU=1` to fail without a GPU.
pub fn devices() -> Vec<Device> {
    let mut devices = vec![Device::cpu()];
    devices.extend(gpu());
    devices
}

pub fn gpu() -> Option<Device> {
    match Device::cuda(0) {
        Ok(device) => Some(device),
        Err(error) if std::env::var_os("NN_REQUIRE_GPU").is_some() => panic!("{error}"),
        Err(_) => None,
    }
}

/// Checks values. The tolerance is relative to the largest one.
#[track_caller]
pub fn close(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let sizes = expected.iter().filter(|e| e.is_finite()).map(|e| e.abs());
    let limit = tolerance * sizes.fold(0.0, f32::max);
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let same = a == e || (a.is_nan() && e.is_nan());
        assert!(
            same || (a - e).abs() <= limit,
            "{name}: value {i} is {a}, expected {e}"
        );
    }
}

/// Repeatable values, spread like a bell curve around 0.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() >> 16) as usize % limit
    }

    pub fn floats(&mut self, count: usize) -> Vec<f32> {
        let mut one = || (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        (0..count).map(|_| (one() + one() + one()) * 2.0).collect()
    }
}
