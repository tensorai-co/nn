# nn

Fast neural-network operations for Rust, on CPUs and NVIDIA GPUs.

## What is nn?

A language model is a long chain of a few operations: matrix products,
attention, normalization and some simpler math. `nn` provides these operations.
You put them together to run a model.

Each operation works the same on every device. Where a GPU has faster
instructions, `nn` uses them automatically, and otherwise it falls back to a
version that runs everywhere.

`nn` does not load files, split text into tokens or know about specific models.

## Install

```toml
[dependencies]
tensorai-nn = { git = "https://github.com/tensorai-co/nn", features = ["cuda", "fetch"] }
```

In code, the library is called `nn`. It needs Rust 1.88 or later. Without
features it runs on the CPU only.

| Feature | What it adds |
|---|---|
| `cuda` | NVIDIA GPUs, from Turing (RTX 20, T4) on |
| `fetch` | Downloads NVIDIA's compiler during the build if none is installed |

With `cuda`, the build looks for the CUDA toolkit, version 13.0 or later. With
`fetch`, you do not need to install it: the build downloads just the compiler
(88 MB, once) from NVIDIA and checks it. NVIDIA's
[license](https://docs.nvidia.com/cuda/eula/index.html) applies to it. To run,
only the NVIDIA driver is needed. A program built with `cuda` also starts on
computers without a GPU.

## Use it

```rust
use nn::{Device, Tensor};

fn main() -> nn::Result<()> {
    let device = Device::best(); // the first GPU, or else the CPU

    let x = Tensor::from_slice(&[1.0_f32, 2.0], [1, 2], &device)?;
    let weight = Tensor::from_slice(&[1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2], &device)?;

    let y = nn::linear(&x, &weight, None)?;
    assert_eq!(y.shape(), [1, 3]);
    assert_eq!(y.to_vec::<f32>()?, [1.0, 2.0, 3.0]);
    Ok(())
}
```

Operations return a new tensor. On a GPU they are queued, and `to_vec` waits
for the result. Weights in `F16` or `BF16` can be used as they are.

All tensors of an operation have to be on one device, and `to_device` moves them. From one GPU to
another, it copies directly and does not wait. To find what a program forgets to move, use `cpu` and
`cpu:1` as two devices: they are the same processor, but `nn` refuses to mix them.

## Attention with a cache

When a model writes text, it keeps the keys and values of earlier tokens.
`slice` and `copy_from` fill such a cache in place, and `attention` reads the
used part without copying it.

```rust
use nn::{AttentionOptions, DType, Device, Tensor};

fn main() -> nn::Result<()> {
    let device = Device::best();
    let (heads, head_dim, limit) = (2, 32, 128);

    let keys = Tensor::zeros([1, heads, limit, head_dim], DType::F32, &device)?;
    let values = Tensor::zeros([1, heads, limit, head_dim], DType::F32, &device)?;

    for token in 0..3 {
        // A real model computes these from the token.
        let new = Tensor::zeros([1, heads, 1, head_dim], DType::F32, &device)?;
        keys.slice(2, token..token + 1)?.copy_from(&new)?;
        values.slice(2, token..token + 1)?.copy_from(&new)?;

        let used = 0..token + 1;
        let options = AttentionOptions::new().causal(true);
        let (k, v) = (keys.slice(2, used.clone())?, values.slice(2, used)?);
        let out = nn::attention(&new, &k, &v, &options)?;
        assert_eq!(out.shape(), [1, heads, 1, head_dim]);
    }
    Ok(())
}
```

If there are fewer key heads than query heads, they are shared. This covers
grouped-query attention. `AttentionOptions` also has a mask, a sliding window,
a sink, a limit for the scores and a bias by distance.

To run many sequences of different lengths at once, as a server does, keep them
in one cache that is divided into pages. `Pages` tells `attention` which pages
belong to which sequence. A part of a sequence can also see ahead, as some models
read pictures: see `Sequence::sees_ahead`.

Newer models also have layers that remember something of a fixed size, however long
the text gets: `gated_delta`, `selective_scan` and `selective_scan_each` keep a table for
each head, and `causal_conv1d` the last few positions. `Pages` also says which of these states belongs to
which sequence.

Tokens usually count their positions one by one. The parts of a picture can have a row and a
column instead: `rope` takes positions in several directions, and so does `Pages::with_positions`.

## Quantized weights

Many models are published with weights of 8 or 4 bits. `linear` and
`grouped_linear` take them directly, so they stay small in memory:

```rust
use nn::{DType, Device, Format, Quantized, Tensor};

fn main() -> nn::Result<()> {
    let device = Device::best();

    // 256 x 128 values of 8 bits, with one scale for each 128 x 128 block
    let codes = Tensor::zeros([256, 128], DType::F8E4M3, &device)?;
    let scales = Tensor::zeros([2, 1], DType::F32, &device)?;
    let weight = Quantized::new(Format::F8E4M3, codes, scales, [128, 128])?;

    let x = Tensor::zeros([1, 128], DType::BF16, &device)?;
    let y = nn::linear(&x, &weight, None)?;
    assert_eq!(y.shape(), [1, 256]);
    Ok(())
}
```

| Format | Values | Used by |
|---|---|---|
| `F8E4M3` | 8-bit floats | FP8 |
| `F4E2M1` | 4-bit floats | MXFP4, NVFP4 |
| `I8`, `U8` | 8-bit integers | INT8 |
| `I4`, `U4` | 4-bit integers | AWQ, GPTQ |

A scale can belong to a row, a group of columns or a block. Only weights are
quantized. Inputs and results stay in `F32`, `F16` or `BF16`.

Call `Quantized::prepare` once after loading. It puts the values into the order that the
GPU reads fastest, without taking more memory. The results stay the same.

## Operations

| Group | Functions |
|---|---|
| Layers | `linear`, `grouped_linear`, `embedding`, `rms_norm`, `layer_norm`, `round_rows`, `round_nvfp4`, `attention` |
| Layers with a state | `gated_delta`, `selective_scan`, `selective_scan_each`, `causal_conv1d` |
| Joined | `store_heads`, `add_rms_norm`, `gated_rms_norm`, `add_gated`, `top_k_softmax`, `causal_conv1d_silu`, `gated_delta_rates` |
| Positions | `rope`, `rope_interleaved`, `rope_frequencies` |
| Activations | `silu`, `glu`, `swiglu`, `swiglu_with`, `gelu`, `gelu_tanh`, `relu`, `sigmoid`, `tanh`, `softplus`, `softmax`, `xielu` |
| Math | `add`, `sub`, `mul`, `div`, `affine`, `clamp`, `exp`, `sqrt`, `matmul` |
| Over a dimension | `sum`, `mean`, `max`, `weighted_sum` |
| Selection | `argmax`, `top_k`, `argsort`, `gather`, `masked_fill`, `cat` |

`grouped_linear` multiplies each row by its own choice of several weights. A
mixture of experts needs this.

The joined functions do what several others do one after the other, such as adding and then
normalizing. Every GPU call takes about 3 µs, even if there is almost nothing to do, so fewer
calls make a model faster when it writes one token at a time.

`Linear`, `Embedding`, `RmsNorm` and `LayerNorm` hold weights and call the
function of the same name.

[TODO.md](https://github.com/tensorai-co/nn/blob/main/docs/TODO.md) lists what is
still missing, and what belongs in `nn`.

## Choose a kernel

A kernel is one way to run an operation. Five operations have several:

| Operation | Kernel | Runs on |
|---|---|---|
| `linear` | `cublaslt` | NVIDIA GPUs, if NVIDIA's cuBLAS library is installed |
| `linear` | `tensor_core` | `F16` and `BF16` on Ampere GPUs and later |
| `linear`, `grouped_linear` | `direct` | Quantized weights, with `F16` and `BF16` on Ampere GPUs and later |
| `linear` | `portable` | Every GPU |
| `grouped_linear` | `tensor_core` | `F16` and `BF16` on Ampere GPUs and later |
| `grouped_linear` | `portable` | Every GPU |
| `attention` | `flash` | `F16` and `BF16` on Ampere GPUs and later, common head sizes |
| `attention` | `portable` | Every GPU |
| `gated_delta`, `selective_scan` | `split` | Every GPU, for keys of 32, 64 or up to 256 values |
| `gated_delta`, `selective_scan`, `selective_scan_each` | `portable` | Every GPU |

The first one that fits is used, or `portable` where it is faster for the size at
hand. `nn::kernels(&device)` lists them. To compare results, or to look for a
problem, choose one yourself:

```rust
use nn::{Device, KernelPolicy};

let device = Device::best();
let portable = device.with_kernels(KernelPolicy::Portable);
let flash = device.with_kernels(KernelPolicy::Named("flash"));
```

## Speed

Milliseconds on an NVIDIA L40S with `BF16`, next to PyTorch 2.14.0. Lower is
better.

| Operation | Size | `nn` | PyTorch |
|---|---|---|---|
| `linear` | 1 × 4096 to 4096 | 0.019 | 0.019 |
| `linear` | 512 × 4096 to 4096 | 0.064 | 0.065 |
| `linear` | 2048 × 4096 to 16384 | 1.017 | 1.010 |
| `linear`, FP8 weight | 1 × 4096 to 4096 | 0.013 | 0.094 |
| `linear`, FP8 weight | 512 × 4096 to 4096 | 0.092 | 0.145 |
| `linear`, FP8 weight | 2048 × 4096 to 4096 | 0.281 | 0.351 |
| `grouped_linear` | 256 × 2048 to 768, 128 weights | 0.537 | 0.849 |
| `grouped_linear` | 4096 × 2048 to 768, 128 weights | 1.082 | 0.959 |
| `attention` | 1 token, 4096 keys | 0.023 | 0.037 |
| `attention` | 512 tokens, 512 keys | 0.025 | 0.025 |
| `attention` | 4096 tokens, 4096 keys | 0.747 | 0.662 |
| `attention` | 64 sequences, each 1 token and 1000 keys | 0.455 | 1.459 |
| `attention` | 8 sequences, each 512 tokens | 0.168 | 0.199 |
| `argsort` | 32 × 131072 | 0.449 | 0.582 |
| `softmax` | 4096 × 4096 | 0.032 | 0.054 |
| `rms_norm` | 4096 × 4096 | 0.021 | 0.022 |
| `gelu` | 4096 × 4096 | 0.037 | 0.018 |

- **Attention** uses 32 heads of size 128. The rows with several sequences
  use `Pages` and 8 key heads. PyTorch cannot share key heads there, so it gets
  keys and values that were padded and repeated beforehand.
- **FP8** has no operation of its own in PyTorch, so there the weight is unpacked
  before each product.
- **Grouped products** have none either. The fastest way we found is to sort the
  rows, pad each group to the longest one, and call `bmm` once.
- **`linear`** uses cuBLASLt here, as PyTorch does. Without that library,
  `tensor_core` takes 0.063, 0.108 and 1.559 ms for the first three rows.

For whole models, [`llm`](https://github.com/tensorai-co/llm#speed) compares its
speed with vLLM and llama.cpp.

`cargo bench --features cuda` measures every kernel on your own GPU.

## Build settings

By default, GPU code is built for the cards in the computer that runs the
build. These environment variables change that:

| Variable | Meaning |
|---|---|
| `NN_TARGETS` | `native`, `all`, or a list such as `sm_89,sm_90` |
| `NN_OFFLINE` | Set to `1` to never download anything |
| `NN_CACHE_DIR` | Where to keep the downloaded compiler |

Use `NN_TARGETS=all` for a program that you give to others.

## Tests

```sh
cargo test                    # CPU
cargo test --features cuda    # CPU and GPU
```

The tests compare results with PyTorch, and every GPU kernel with the
CPU version. They have been run on an NVIDIA L40S. Other cards are supported by
the build, but have not been tested yet.

These models have been run with `nn` and compared with Hugging Face Transformers:

| Model | Weights | Same next token as Transformers in `F32` |
|---|---|---|
| Qwen3-0.6B | `F32` | 120 of 120 |
| Qwen3-30B-A3B | FP8 | 464 of 484 |
| gpt-oss-20b | MXFP4 | 462 of 480 |

The last two were run in `BF16`, which rounds a little. Transformers in `BF16`
also differs from its own `F32` result: it has the same next token for 339 of 355
positions with Qwen3-30B-A3B, and for 339 of 351 with gpt-oss-20b.

## License

MIT
