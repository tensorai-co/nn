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
grouped-query attention.

## Operations

| Group | Functions |
|---|---|
| Layers | `linear`, `embedding`, `rms_norm`, `attention` |
| Positions | `rope`, `rope_frequencies` |
| Activations | `silu`, `swiglu`, `softmax` |
| Math | `add`, `mul` |
| Selection | `argmax`, `top_k`, `gather` |

`Linear`, `Embedding` and `RmsNorm` hold weights and call the function of the
same name.

## Choose a kernel

A kernel is one way to run an operation. `linear` and `attention` have several:

| Operation | Kernel | Runs on |
|---|---|---|
| `linear` | `cublaslt` | NVIDIA GPUs, if NVIDIA's cuBLAS library is installed |
| `linear` | `tensor_core` | `F16` and `BF16` on Ampere GPUs and later |
| `linear` | `portable` | Every GPU |
| `attention` | `flash` | `F16` and `BF16` on Ampere GPUs and later, common head sizes |
| `attention` | `portable` | Every GPU |

The first one that fits is used. `nn::kernels(&device)` lists them. To compare
results, or to look for a problem, choose one yourself:

```rust
use nn::{Device, KernelPolicy};

let device = Device::best();
let portable = device.with_kernels(KernelPolicy::Portable);
let flash = device.with_kernels(KernelPolicy::Named("flash"));
```

## Speed

Milliseconds on an NVIDIA L40S with `BF16`, next to PyTorch 2.9.1. Lower is
better.

| Operation | Size | `nn` | PyTorch |
|---|---|---|---|
| `linear` | 1 × 4096 to 4096 | 0.018 | 0.019 |
| `linear` | 512 × 4096 to 4096 | 0.064 | 0.065 |
| `linear` | 2048 × 4096 to 16384 | 1.007 | 1.011 |
| `attention` | 1 token, 4096 keys | 0.022 | 0.036 |
| `attention` | 512 tokens, 512 keys | 0.024 | 0.024 |
| `attention` | 4096 tokens, 4096 keys | 0.727 | 0.664 |

Attention uses 32 heads of size 128. `linear` uses cuBLASLt here, as PyTorch
does. Without that library, `tensor_core` takes 0.069, 0.107 and 1.556 ms.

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

## License

MIT
