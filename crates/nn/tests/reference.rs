//! Results must match PyTorch's, which are saved in `reference.json`.

mod common;

use common::{close, devices};
use nn::{AttentionOptions, DType, Device, Tensor};
use serde_json::Value;

struct Reference(Value);

impl Reference {
    fn load() -> Self {
        Self(serde_json::from_str(include_str!("reference.json")).unwrap())
    }

    fn values(&self, name: &str) -> Vec<f32> {
        let data = self.0[name]["data"].as_array().unwrap();
        data.iter().map(|v| v.as_f64().unwrap() as f32).collect()
    }

    fn tensor(&self, name: &str, device: &Device) -> Tensor {
        let shape = self.0[name]["shape"].as_array().unwrap();
        let shape: Vec<usize> = shape.iter().map(|v| v.as_u64().unwrap() as usize).collect();
        Tensor::from_slice(&self.values(name), shape, device).unwrap()
    }

    fn check(&self, name: &str, actual: &Tensor) {
        let shape: Vec<u64> = actual.shape().iter().map(|&v| v as u64).collect();
        assert_eq!(self.0[name]["shape"], Value::from(shape), "{name}");
        let actual = actual.cast(DType::F32).unwrap().to_vec().unwrap();
        close(name, &actual, &self.values(name), 2e-5);
    }
}

#[test]
fn matches_pytorch() {
    let r = Reference::load();
    for device in devices() {
        let get = |name| r.tensor(name, &device);
        let ints = |name| r.tensor(name, &device).cast(DType::I32).unwrap();
        let (x, w) = (get("x"), get("w"));
        r.check("rms_norm", &nn::rms_norm(&x, &w, 1e-5).unwrap());
        r.check("softmax", &nn::softmax(&x).unwrap());
        r.check("silu", &nn::silu(&x).unwrap());
        r.check("swiglu", &nn::swiglu(&x, &w).unwrap());
        r.check("argmax", &nn::argmax(&x).unwrap());
        let (values, indices) = nn::top_k(&x, 3).unwrap();
        r.check("top_k", &values);
        r.check("top_k_indices", &indices);
        r.check("top_k", &nn::gather(&x, &indices).unwrap());
        r.check(
            "embedding",
            &nn::embedding(&ints("ids"), &get("table")).unwrap(),
        );
        let bias = get("bias");
        r.check(
            "linear",
            &nn::linear(&x, &get("weight"), Some(&bias)).unwrap(),
        );
        let (q, k, v) = (get("q"), get("k"), get("v"));
        let frequencies = nn::rope_frequencies(8, 10000.0, &device).unwrap();
        r.check("rope", &nn::rope(&q, &ints("pos"), &frequencies).unwrap());
        let mask = get("mask").cast(DType::Bool).unwrap();
        for (name, options) in [
            ("attention", AttentionOptions::new()),
            ("attention_causal", AttentionOptions::new().causal(true)),
            ("attention_mask", AttentionOptions::new().mask(mask)),
        ] {
            r.check(name, &nn::attention(&q, &k, &v, &options).unwrap());
        }
    }
}
