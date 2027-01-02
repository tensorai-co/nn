//! Rules that hold on every device.

mod common;

use common::{Random, close, devices};
use nn::{AttentionOptions, DType, Device, Error, KernelPolicy, Pages, Sequence, Tensor};

fn random(shape: &[usize], seed: u64, device: &Device) -> Tensor {
    let values = Random::new(seed).floats(shape.iter().product());
    Tensor::from_slice(&values, shape, device).unwrap()
}

#[test]
fn views_share_memory_and_keep_order() {
    for device in devices() {
        let values: Vec<i32> = (0..24).collect();
        let x = Tensor::from_slice(&values, [2, 3, 4], &device).unwrap();
        let y = x.transpose(1, 2).unwrap().slice(1, 1..3).unwrap();
        assert_eq!(y.shape(), [2, 2, 3]);
        let expected = [1, 5, 9, 2, 6, 10, 13, 17, 21, 14, 18, 22];
        assert_eq!(y.to_vec::<i32>().unwrap(), expected);
        assert_eq!(y.reshape([12]).unwrap().to_vec::<i32>().unwrap(), expected);
        y.copy_from(&Tensor::zeros([2, 2, 3], DType::I32, &device).unwrap())
            .unwrap();
        let left = x.to_vec::<i32>().unwrap();
        assert_eq!(&left[..8], [0, 0, 0, 3, 4, 0, 0, 7]);
    }
}

#[test]
fn copies_within_one_tensor() {
    for device in devices() {
        let x = Tensor::from_slice(&[1, 2, 3, 4, 5], [5], &device).unwrap();
        let (from, to) = (x.slice(0, 0..4).unwrap(), x.slice(0, 1..5).unwrap());
        to.copy_from(&from).unwrap();
        assert_eq!(x.to_vec::<i32>().unwrap(), [1, 1, 2, 3, 4]);

        // Large enough that a GPU would overwrite values before it reads them
        let count = 100_000;
        let start: Vec<i32> = (0..count).collect();
        let shifted: Vec<i32> = (0..count).map(|i| (i - 1).max(0)).collect();
        let size = count as usize;
        let x = Tensor::from_slice(&start, [size], &device).unwrap();
        let part = x.slice(0, 0..size - 1).unwrap();
        let to = x.slice(0, 1..size).unwrap();
        to.copy_from(&part).unwrap();
        assert_eq!(x.to_vec::<i32>().unwrap(), shifted);

        // Here the values, the indices and the target are all the same.
        let turned: Vec<i32> = start.iter().rev().copied().collect();
        let x = Tensor::from_slice(&turned, [size], &device).unwrap();
        x.index_copy(0, &x, &x).unwrap();
        assert_eq!(x.to_vec::<i32>().unwrap(), start);
    }
}

#[test]
fn casts() {
    for device in devices() {
        let x = Tensor::from_slice(&[0.0f32, 1.5, -2.75, 1000.0], [4], &device).unwrap();
        for dtype in [DType::F16, DType::BF16] {
            let y = x.cast(dtype).unwrap().cast(DType::F32).unwrap();
            assert_eq!(y.to_vec::<f32>().unwrap(), [0.0, 1.5, -2.75, 1000.0]);
        }
        let ints = x.cast(DType::I32).unwrap();
        assert_eq!(ints.to_vec::<i32>().unwrap(), [0, 1, -2, 1000]);
        let bools = x.cast(DType::Bool).unwrap();
        assert_eq!(bools.to_vec::<bool>().unwrap(), [false, true, true, true]);
        assert!(x.to_vec::<i32>().is_err());
    }
}

#[test]
fn rounding_matches_the_half_crate() {
    // Halfway cases, tiny values, overflow and NaN.
    let mut values = vec![1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 65519.9, 65520.0, 1e-7];
    values.extend([5.96e-8, 1e-40, f32::MAX, f32::INFINITY, f32::NAN, -0.0]);
    values.extend(Random::new(5).floats(2000));
    for device in devices() {
        let x = Tensor::from_slice(&values, [values.len()], &device).unwrap();
        let f16s = x.cast(DType::F16).unwrap().to_vec::<half::f16>().unwrap();
        let bf16s = x.cast(DType::BF16).unwrap().to_vec::<half::bf16>().unwrap();
        for (i, &v) in values.iter().enumerate() {
            let (a, b) = (half::f16::from_f32(v), half::bf16::from_f32(v));
            assert!(f16s[i] == a || (a.is_nan() && f16s[i].is_nan()), "{v}");
            assert!(bf16s[i] == b || (b.is_nan() && bf16s[i].is_nan()), "{v}");
        }
    }
}

#[test]
fn broadcasting() {
    for device in devices() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &device).unwrap();
        let b = Tensor::from_slice(&[10.0, 20.0], [2, 1], &device).unwrap();
        let sum = nn::add(&a, &b).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(sum, [11.0, 12.0, 13.0, 24.0, 25.0, 26.0]);
        let c = Tensor::from_slice(&[2.0, 0.0, 1.0], [3], &device).unwrap();
        let product = nn::mul(&c, &a).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(product, [2.0, 0.0, 3.0, 8.0, 0.0, 6.0]);
        assert!(nn::add(&a, &a.transpose(0, 1).unwrap()).is_err());
    }
}

#[test]
fn one_token_at_a_time_equals_all_at_once() {
    for device in devices() {
        for dtype in [DType::F32, DType::BF16] {
            let x = random(&[2, 4, 70, 64], 1, &device).cast(dtype).unwrap();
            let kv = random(&[2, 2, 70, 64], 2, &device).cast(dtype).unwrap();
            let options = AttentionOptions::new().causal(true);
            let full = nn::attention(&x, &kv, &kv, &options).unwrap();
            for i in [0, 1, 40, 69] {
                let q = x.slice(2, i..i + 1).unwrap();
                let past = kv.slice(2, 0..i + 1).unwrap();
                let step = nn::attention(&q, &past, &past, &options).unwrap();
                let expected = full.slice(2, i..i + 1).unwrap();
                let get = |t: Tensor| t.cast(DType::F32).unwrap().to_vec().unwrap();
                close("step", &get(step), &get(expected), 0.01);
            }
        }
    }
}

#[test]
fn a_position_that_sees_nothing_gives_zeros() {
    for device in devices() {
        for dtype in [DType::F32, DType::BF16] {
            let x = random(&[1, 1, 3, 32], 3, &device).cast(dtype).unwrap();
            let mut mask = vec![true; 9];
            mask[3..6].fill(false);
            let mask = Tensor::from_slice(&mask, [3, 3], &device).unwrap();
            let options = AttentionOptions::new().mask(mask);
            let y = nn::attention(&x, &x, &x, &options).unwrap();
            let y = y.cast(DType::F32).unwrap().to_vec::<f32>().unwrap();
            assert!(y[32..64].iter().all(|&v| v == 0.0));
            assert!(y[..32].iter().all(|&v| v != 0.0 && v.is_finite()));
        }
    }
}

#[test]
fn chosen_blocks_equal_a_mask() {
    for device in devices() {
        let get = |x: Tensor| x.to_vec::<f32>().unwrap();
        let (q, k) = (
            random(&[1, 2, 2, 32], 3, &device),
            random(&[1, 2, 16, 32], 4, &device),
        );
        // The first query sees block 1 of 4 keys, and the second one blocks 0 and 2. Both see
        // the keys from 12 on.
        let chosen = [[false, true, false], [true, false, true]];
        let sees = |row: &[bool; 3], key: usize| key >= 12 || row[key / 4];
        let mask: Vec<bool> = chosen
            .iter()
            .flat_map(|row| (0..16).map(|key| sees(row, key)))
            .collect();
        let chosen = Tensor::from_slice(chosen.as_flattened(), [2, 3], &device).unwrap();
        let mask = Tensor::from_slice(&mask, [2, 16], &device).unwrap();
        let causal = AttentionOptions::new().causal(true);
        let run = |options: AttentionOptions| get(nn::attention(&q, &k, &k, &options).unwrap());
        let expected = run(causal.clone().mask(mask));
        close(
            "chosen",
            &run(causal.clone().chosen(chosen.clone(), 4)),
            &expected,
            1e-5,
        );

        // The same keys in pages, as two sequences with one query each
        let pages = [15, 16].map(|count| Sequence {
            pages: vec![0, 1],
            cached: count - 1,
            new: 1,
            ..Sequence::default()
        });
        let pages = Pages::new(8, &pages, &device).unwrap();
        let found = run(causal.chosen(chosen, 4).pages(pages));
        close("chosen in pages", &found, &expected, 1e-5);
    }
}

#[test]
fn square_roots() {
    for device in devices() {
        let x = Tensor::from_slice(&[0.0_f32, 0.25, 2.0, 1e6], [4], &device).unwrap();
        let found = nn::sqrt(&x).unwrap().to_vec::<f32>().unwrap();
        close("sqrt", &found, &[0.0, 0.5, 2.0_f32.sqrt(), 1e3], 1e-6);
    }
}

#[test]
fn ties_and_order() {
    for device in devices() {
        let x = Tensor::from_slice(&[3.0, 7.0, 7.0, 1.0, -1.0, 7.0], [1, 6], &device).unwrap();
        assert_eq!(nn::argmax(&x).unwrap().to_vec::<i32>().unwrap(), [1]);
        let (_, indices) = nn::top_k(&x, 5).unwrap();
        assert_eq!(indices.to_vec::<i32>().unwrap(), [1, 2, 5, 0, 3]);
    }
}

#[test]
fn xielu_bends_on_both_sides() {
    for device in devices() {
        let x =
            Tensor::from_slice(&[-20.0_f32, -1.5, -0.001, 0.0, 0.25, 3.0], [6], &device).unwrap();
        let found = nn::xielu(&x, 0.8, 1.1).unwrap().to_vec::<f32>().unwrap();
        let expected = [10.9, 0.0454432, -0.0004995, 0.0, 0.175, 8.7];
        close("xielu", &found, &expected, 1e-6);
    }
}

#[test]
fn empty_tensors() {
    for device in devices() {
        let x = Tensor::zeros([0, 4], DType::F32, &device).unwrap();
        let weight = random(&[3, 4], 1, &device);
        assert_eq!(nn::linear(&x, &weight, None).unwrap().shape(), [0, 3]);
        assert!(nn::silu(&x).unwrap().to_vec::<f32>().unwrap().is_empty());
        let ids = Tensor::zeros([0], DType::I32, &device).unwrap();
        assert_eq!(nn::embedding(&ids, &weight).unwrap().shape(), [0, 4]);
    }
}

#[test]
fn bad_input_is_an_error() {
    for device in devices() {
        let x = random(&[2, 4], 1, &device);
        let short = random(&[3], 1, &device);
        assert!(matches!(
            nn::rms_norm(&x, Some(&short), 1e-6),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            nn::linear(&x, x.transpose(0, 1).unwrap(), None),
            Err(Error::Shape(_))
        ));
        assert!(matches!(nn::embedding(&x, &x), Err(Error::DType { .. })));
        assert!(nn::top_k(&x, 5).is_err());
        assert!(nn::top_k(&x, 0).is_err());
        assert!(x.reshape([3, 3]).is_err());
        assert!(x.slice(1, 2..9).is_err());
        assert!(x.transpose(0, 2).is_err());
        assert!(Tensor::from_slice(&[1.0f32], [2], &device).is_err());
        assert!(Tensor::zeros([usize::MAX, 2], DType::F32, &device).is_err());
        let q = random(&[1, 1, 4, 8], 1, &device);
        let k = random(&[1, 1, 2, 8], 1, &device);
        let options = AttentionOptions::new().causal(true);
        assert!(nn::attention(&q, &k, &k, &options).is_err());
    }
}

#[test]
fn ids_outside_the_table() {
    for device in devices() {
        let table = random(&[4, 2], 1, &device);
        for id in [4, -1, i32::MAX] {
            let ids = Tensor::from_slice(&[0, id], [2], &device).unwrap();
            match nn::embedding(&ids, &table) {
                Ok(rows) => {
                    let rows = rows.to_vec::<f32>().unwrap();
                    assert!(rows[0].is_finite() && rows[2].is_nan() && rows[3].is_nan());
                }
                Err(error) => assert!(matches!(error, Error::Index(_))),
            }
        }
    }
}

#[test]
fn device_names() {
    let cpu: Device = "cpu".parse().unwrap();
    assert_eq!(cpu, Device::cpu());
    assert_eq!(cpu.to_string(), "cpu");
    let other: Device = "cpu:1".parse().unwrap();
    assert_ne!(other, cpu);
    assert_eq!(other.to_string(), "cpu:1");
    for text in ["", "tpu", "cuda:x", "cpu:0", "cpu:x", "cuda:999"] {
        assert!(text.parse::<Device>().is_err(), "{text}");
    }
}

#[test]
fn every_operation_ends_with_a_portable_kernel() {
    for device in devices() {
        let kernels = nn::kernels(&device);
        for operation in ["linear", "attention"] {
            let last = kernels.iter().rfind(|k| k.operation == operation).unwrap();
            assert!(last.name == "portable" && last.available);
        }
        let portable = device.with_kernels(KernelPolicy::Portable);
        assert_eq!(portable, device);
    }
}

#[test]
fn sequences_in_pages_equal_each_one_alone() {
    let mut random = Random::new(1);
    for device in devices() {
        let mut tensor = |shape: &[usize]| {
            let values = random.floats(shape.iter().product());
            Tensor::from_slice(&values, shape, &device).unwrap()
        };
        let (k, v) = (tensor(&[1, 2, 40, 32]), tensor(&[1, 2, 40, 32]));
        let q = tensor(&[1, 4, 14, 32]);
        let sequence = |pages: &[usize], cached, new| Sequence {
            pages: pages.into(),
            cached,
            new,
            ..Sequence::default()
        };
        // Pages of 8. The first two sequences share one.
        let sequences = [
            sequence(&[3, 0], 8, 4),
            sequence(&[3], 7, 1),
            sequence(&[4, 1], 0, 9),
        ];
        let pages = Pages::new(8, &sequences, &device).unwrap();
        let positions = [8, 9, 10, 11, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(pages.positions().to_vec::<i32>().unwrap(), positions);
        let causal = AttentionOptions::new().causal(true);
        let together = nn::attention(&q, &k, &v, &causal.clone().pages(pages)).unwrap();
        let mut first = 0;
        for Sequence {
            pages, cached, new, ..
        } in sequences
        {
            let collect = |cache: &Tensor| {
                let pages: Vec<Tensor> = pages
                    .iter()
                    .map(|p| cache.slice(2, p * 8..p * 8 + 8).unwrap())
                    .collect();
                let all = nn::cat(&pages.iter().collect::<Vec<_>>(), 2).unwrap();
                all.slice(2, 0..cached + new).unwrap()
            };
            let q = q.slice(2, first..first + new).unwrap();
            let alone = nn::attention(&q, &collect(&k), &collect(&v), &causal).unwrap();
            let part = together.slice(2, first..first + new).unwrap();
            let get = |x: &Tensor| x.to_vec::<f32>().unwrap();
            close("sequence", &get(&part), &get(&alone), 1e-5);
            first += new;
        }
    }
}

/// A picture in a text, whose parts see each other in both directions.
#[test]
fn a_part_of_a_sequence_can_see_ahead() {
    const LENGTH: usize = 20;
    let picture = 5..14;
    for (device, window) in devices()
        .into_iter()
        .flat_map(|d| [(d.clone(), None), (d, Some(4))])
    {
        let (k, v) = (
            random(&[1, 2, 24, 32], 1, &device),
            random(&[1, 2, 24, 32], 2, &device),
        );
        let q = random(&[1, 4, LENGTH, 32], 3, &device);
        let sequence = |places: std::ops::Range<usize>, sees_ahead| Sequence {
            pages: vec![0, 1, 2],
            cached: places.start,
            new: places.len(),
            state: 0,
            sees_ahead,
        };
        let parts = [
            sequence(0..picture.start, false),
            sequence(picture.clone(), true),
            sequence(picture.end..LENGTH, false),
        ];
        let pages = Pages::new(8, &parts, &device).unwrap();
        let positions: Vec<i32> = (0..LENGTH as i32).collect();
        assert_eq!(pages.positions().to_vec::<i32>().unwrap(), positions);
        let mut options = AttentionOptions::new().causal(true).pages(pages);
        options.window = window;
        let y = nn::attention(&q, &k, &v, &options).unwrap();

        let sees = |row: usize, key: usize| {
            let is_near = window.is_none_or(|window| key + window > row);
            is_near && (key <= row || picture.contains(&row) && picture.contains(&key))
        };
        let places = (0..LENGTH).flat_map(|row| (0..LENGTH).map(move |key| (row, key)));
        let mask: Vec<bool> = places.map(|(row, key)| sees(row, key)).collect();
        let mask = Tensor::from_slice(&mask, [LENGTH, LENGTH], &device).unwrap();
        let [k, v] = [k, v].map(|x| x.slice(2, 0..LENGTH).unwrap());
        let options = AttentionOptions::new().mask(mask);
        let expected = nn::attention(&q, &k, &v, &options).unwrap();
        let get = |x: &Tensor| x.to_vec::<f32>().unwrap();
        close("picture", &get(&y), &get(&expected), 1e-5);
    }
}

/// Runs all layers that have a state. `slots` has one for each sequence.
fn with_states(
    inputs: &[Tensor; 6],
    states: &[Tensor; 3],
    sequences: &[(usize, usize, usize)],
    device: &Device,
) -> nn::Result<[Tensor; 3]> {
    let sequences: Vec<_> = sequences
        .iter()
        .map(|&(cached, new, state)| Sequence {
            pages: vec![0, 1],
            cached,
            new,
            state,
            sees_ahead: false,
        })
        .collect();
    let pages = Pages::new(16, &sequences, device)?;
    let [x, weight, q, v, decay, rate] = inputs;
    Ok([
        nn::causal_conv1d(x, weight, &states[0], &pages)?,
        nn::gated_delta(q, q, v, decay, rate, &states[1], &pages)?,
        nn::selective_scan(q, q, v, decay, rate, &states[2], &pages)?,
    ])
}

#[test]
fn rows_are_rounded_to_steps_of_their_largest_value() {
    for device in devices() {
        // The largest value of the first row is 127 steps of 0.5. Halves go to the even step.
        let x = [-63.5f32, 0.7, 0.75, 1.25, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0];
        let x = Tensor::from_slice(&x, [2, 5], &device).unwrap();
        let y = nn::round_rows(&x).unwrap().to_vec::<f32>().unwrap();
        let expected = [-63.5, 0.5, 1.0, 1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0];
        close("round_rows", &y, &expected, 1e-6);
    }
}

/// The numbers are from the code of Bienenelfe 1.1 in Transformers.
#[test]
fn groups_are_rounded_to_four_bits() {
    let x = [
        [
            6.0f32, -5.0, 0.25, 0.75, -1.75, 2.5, 3.5, 1.25, 0.1, -0.3, 4.9, 5.1, 0.0, 1.0, -2.0,
            3.0,
        ],
        [
            1e-4, -2e-3, 1e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5e-4,
        ],
        [
            0.77, -0.1, 0.2, 0.3, 0.05, 0.6, 0.41, 0.33, -0.52, 0.11, 0.9, -0.9, 0.07, 0.15, 0.25,
            0.35,
        ],
    ];
    let expected = [
        [
            6.0f32, -4.0, 0.0, 1.0, -2.0, 2.0, 4.0, 1.0, 0.0, -0.5, 4.0, 6.0, 0.0, 1.0, -2.0, 3.0,
        ],
        [
            0.0,
            -0.001953125,
            0.0009765625,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0009765625,
        ],
        [
            0.625, -0.078125, 0.234375, 0.3125, 0.078125, 0.625, 0.46875, 0.3125, -0.46875,
            0.078125, 0.9375, -0.9375, 0.078125, 0.15625, 0.234375, 0.3125,
        ],
    ];
    for device in devices() {
        let x = Tensor::from_slice(x.as_flattened(), [3, 16], &device).unwrap();
        let y = nn::round_nvfp4(&x).unwrap().to_vec::<f32>().unwrap();
        close("round_nvfp4", &y, expected.as_flattened(), 0.0);
        assert!(nn::round_nvfp4(&x.slice(1, 0..12).unwrap()).is_err());
    }
}

/// With the same speed for all values of a head, it is the same as `selective_scan`.
#[test]
fn selective_scan_each_with_equal_speeds() {
    const LENGTH: usize = 9;
    for device in devices() {
        let q = random(&[LENGTH, 4], 1, &device);
        let k = random(&[LENGTH, 4], 2, &device);
        let v = random(&[LENGTH, 6], 3, &device);
        let rate = nn::sigmoid(&random(&[LENGTH, 6], 4, &device)).unwrap();
        let speed = Tensor::from_slice(&[-0.5f32; 24], [6, 4], &device).unwrap();
        let decay = nn::exp(&nn::affine(&rate, -0.5, 0.0).unwrap()).unwrap();
        let states = [[2, 6, 4, 1], [2, 6, 4, 1]];
        let states = states.map(|shape| random(&shape, 5, &device));
        let sequence = Sequence {
            pages: vec![0],
            cached: 0,
            new: LENGTH,
            state: 1,
            sees_ahead: false,
        };
        let pages = Pages::new(16, &[sequence], &device).unwrap();
        let row = |x: &Tensor| x.reshape([LENGTH, 1, 4]).unwrap();
        let wide = v.reshape([LENGTH, 6, 1]).unwrap();
        let expected =
            nn::selective_scan(&row(&q), &row(&k), &wide, &decay, &rate, &states[0], &pages);
        let state = states[1].reshape([2, 6, 4]).unwrap();
        let y = nn::selective_scan_each(&q, &k, &v, &speed, &rate, &state, &pages).unwrap();
        let get = |x: &Tensor| x.to_vec::<f32>().unwrap();
        close("result", &get(&y), &get(&expected.unwrap()), 1e-5);
        close("state", &get(&states[1]), &get(&states[0]), 1e-5);
    }
}

/// With the same decay for all values of a key, it is the same as one decay for each head.
#[test]
fn gated_delta_with_equal_decays() {
    const LENGTH: usize = 9;
    for device in devices() {
        let q = random(&[LENGTH, 2, 32], 1, &device);
        let k = random(&[LENGTH, 2, 32], 2, &device);
        let v = random(&[LENGTH, 2, 40], 3, &device);
        let share = |seed| nn::sigmoid(&random(&[LENGTH, 2], seed, &device)).unwrap();
        let (decay, rate) = (share(4), share(5));
        let zeros = Tensor::zeros([LENGTH, 2, 32], DType::F32, &device).unwrap();
        let each = nn::add(&decay.reshape([LENGTH, 2, 1]).unwrap(), &zeros).unwrap();
        let sequence = Sequence {
            pages: vec![0],
            cached: 3,
            new: LENGTH,
            state: 1,
            sees_ahead: false,
        };
        let pages = Pages::new(16, &[sequence], &device).unwrap();
        let [one, other] = [decay, each].map(|decay| {
            let state = random(&[2, 2, 32, 40], 6, &device);
            let y = nn::gated_delta(&q, &k, &v, &decay, &rate, &state, &pages).unwrap();
            [y, state].map(|x| x.to_vec::<f32>().unwrap())
        });
        close("result", &one[0], &other[0], 1e-5);
        close("state", &one[1], &other[1], 1e-5);
    }
}

#[test]
fn states_can_be_filled_in_any_number_of_steps() {
    const LENGTH: usize = 20;
    for device in devices() {
        let x = random(&[LENGTH, 6], 1, &device);
        let weight = random(&[4, 6], 2, &device);
        let q = random(&[LENGTH, 2, 16], 3, &device);
        let v = random(&[LENGTH, 4, 5], 4, &device);
        let decay = nn::sigmoid(&random(&[LENGTH, 4], 5, &device)).unwrap();
        let rate = nn::sigmoid(&random(&[LENGTH, 4], 6, &device)).unwrap();
        let part = |range: std::ops::Range<usize>| {
            let part = |x: &Tensor| x.slice(0, range.clone()).unwrap();
            let [x, q, v, decay, rate] = [&x, &q, &v, &decay, &rate].map(part);
            [x, weight.clone(), q, v, decay, rate]
        };
        // Whatever was there before must not matter.
        let states = || {
            [
                random(&[3, 3, 6], 7, &device),
                random(&[3, 4, 16, 5], 8, &device),
                random(&[3, 4, 16, 5], 9, &device),
            ]
        };
        let all = with_states(&part(0..LENGTH), &states(), &[(0, LENGTH, 1)], &device).unwrap();
        for steps in [vec![1; LENGTH], vec![2, 1, 3, 10, 4], vec![19, 1]] {
            let (states, mut cached) = (states(), 0);
            for new in steps {
                let range = cached..cached + new;
                let found =
                    with_states(&part(range.clone()), &states, &[(cached, new, 2)], &device);
                for (found, all) in found.unwrap().iter().zip(&all) {
                    let expected = all.slice(0, range.clone()).unwrap().to_vec::<f32>();
                    let found = found.to_vec::<f32>().unwrap();
                    close("one step", &found, &expected.unwrap(), 1e-5);
                }
                cached += new;
            }
        }
        // Two sequences cannot have one slot, and there are only three.
        for slots in [[1, 1], [1, 3]] {
            let sequences = slots.map(|slot| (0, LENGTH / 2, slot));
            let result = with_states(&part(0..LENGTH), &states(), &sequences, &device);
            assert!(matches!(result, Err(nn::Error::Shape(_))));
        }
    }
}
