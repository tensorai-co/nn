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
fn math_matches_pytorch() {
    let r = Reference::load();
    for device in devices() {
        let get = |name| r.tensor(name, &device);
        let ints = |name| r.tensor(name, &device).cast(DType::I32).unwrap();
        let (sx, sy, mb) = (get("sx"), get("sy"), get("mb"));
        let mask = get("sm").cast(DType::Bool).unwrap();
        let (x, w, bias, ties) = (get("x"), get("w"), get("bias8"), get("ties"));
        for (name, result) in [
            ("sigmoid", nn::sigmoid(&sx)),
            ("relu", nn::relu(&sx)),
            ("tanh", nn::tanh(&sx)),
            ("exp", nn::exp(&sx)),
            ("softplus", nn::softplus(&sx)),
            ("gelu", nn::gelu(&sx)),
            ("gelu_tanh", nn::gelu_tanh(&sx)),
            ("clamp", nn::clamp(&sx, -1.0, 0.5)),
            ("affine", nn::affine(&sx, 3.0, -0.5)),
            ("sub", nn::sub(&sx, &sy)),
            ("div", nn::div(&sx, &sy)),
            ("masked_fill", nn::masked_fill(&sx, &mask, -7.0)),
            ("sum", nn::sum(&mb, 1)),
            ("mean", nn::mean(&mb, 0)),
            ("max", nn::max(&mb, 2)),
            (
                "layer_norm",
                nn::layer_norm(&x, Some(&w), Some(&bias), 1e-5),
            ),
            ("layer_norm_plain", nn::layer_norm(&x, None, None, 1e-5)),
            ("rms_norm_plain", nn::rms_norm(&x, None, 1e-5)),
            ("matmul", nn::matmul(&mb, &get("mc"))),
            ("cat", nn::cat(&[&sx, &sy], 0)),
            (
                "grouped_linear",
                nn::grouped_linear(&get("ga"), get("gw"), None, &ints("gg")),
            ),
            ("argsort", nn::argsort(&ties, false)),
            ("argsort_descending", nn::argsort(&ties, true)),
        ] {
            r.check(name, &result.unwrap());
        }
    }
}

#[test]
fn small_floats_match_pytorch() {
    let r = Reference::load();
    for device in devices() {
        let codes = r
            .tensor("e4m3_codes", &device)
            .cast(DType::U8)
            .unwrap()
            .to_vec::<u8>()
            .unwrap();
        let small = Tensor::from_bytes(&codes, DType::F8E4M3, [codes.len()], &device).unwrap();
        r.check("e4m3_values", &small);
        let rounded = r.tensor("e4m3_from", &device).cast(DType::F8E4M3).unwrap();
        let expected = r.values("e4m3_to");
        let rounded: Vec<f32> = rounded.cast(DType::F32).unwrap().to_vec().unwrap();
        assert_eq!(rounded, expected);
    }
}

#[test]
fn matches_pytorch() {
    let r = Reference::load();
    for device in devices() {
        let get = |name| r.tensor(name, &device);
        let ints = |name| r.tensor(name, &device).cast(DType::I32).unwrap();
        let (x, w) = (get("x"), get("w"));
        r.check("rms_norm", &nn::rms_norm(&x, Some(&w), 1e-5).unwrap());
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
            &nn::linear(&x, get("weight"), Some(&bias)).unwrap(),
        );
        let (q, k, v) = (get("q"), get("k"), get("v"));
        let frequencies = nn::rope_frequencies(8, 10000.0, &device).unwrap();
        let (pos, few) = (ints("pos"), frequencies.slice(0, 0..3).unwrap());
        for (name, result) in [
            ("rope", nn::rope(&q, &pos, &frequencies)),
            ("rope_part", nn::rope(&q, &pos, &few)),
            (
                "rope_interleaved",
                nn::rope_interleaved(&q, &pos, &frequencies),
            ),
            (
                "rope_interleaved_part",
                nn::rope_interleaved(&q, &pos, &few),
            ),
        ] {
            r.check(name, &result.unwrap());
        }
        let mask = get("mask").cast(DType::Bool).unwrap();
        let causal = AttentionOptions::new().causal(true);
        for (name, options) in [
            ("attention", AttentionOptions::new()),
            ("attention_causal", causal.clone()),
            ("attention_mask", AttentionOptions::new().mask(mask)),
            ("attention_window", causal.clone().window(3)),
            ("attention_sink", causal.clone().sink(get("sink"))),
            ("attention_sinks", causal.clone().sink(get("sinks"))),
        ] {
            r.check(name, &nn::attention(&q, &k, &v, &options).unwrap());
        }
        let options = AttentionOptions::new();
        r.check(
            "attention_values",
            &nn::attention(&q, &k, &get("v3"), &options).unwrap(),
        );
    }
}
