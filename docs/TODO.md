# TODO

What `nn` can do today, what is missing, and what will stay out.

The goal is to have the operations ready before work on model code (`llm`)
starts. The numbers come from counting what published models use, in December
2026. [How this was counted](#how-this-was-counted) explains them.

## Start here

Where work stopped on 2026-12-28:

1. **Time `gated_delta` against PyTorch** for the table in the README. The usual fast
   version there is `chunk_gated_delta_rule` from `flash-linear-attention`. On an RTX A6000,
   `nn` takes 0.005 ms for 1 token, 0.40 ms for 64 sequences of 1 token, 4.3 ms for 1 of
   4,096 and 2.9 ms for 8 of 512, with 32 heads and tables of 128 x 128.
2. **Time `grouped_linear` with FP8 weights again.** It now waits for its weights one step
   longer. Before, it could use 8-bit weights that had not arrived yet when the GPU was
   busy. `quantized_weights_on_a_busy_gpu` checks this.
3. **Sparse attention** for Qwen4, the first item of stage 2.
4. `gated_delta` for one long sequence, under [speed](#speed).

## What belongs in nn

An operation is added when all three are true:

1. **It is general.** It takes tensors and plain numbers, never a model's
   settings. An image or audio model could use it unchanged.
2. **It is in demand.** At least three model families from different makers use
   it, or a widely used weight format needs it.
3. **It adds something.** It cannot be built from existing operations, or
   building it that way is clearly slower.

If only the second and third are true, look for the general operation inside
it. For example, many models choose experts in their own way, but all of them
then multiply groups of rows by different weights. Only that part belongs here.

## What works today

- **Layers:** `linear`, `grouped_linear`, `embedding`, `rms_norm`, `layer_norm`, `round_rows`, `round_nvfp4`,
  `attention`
- **Layers with a state of fixed size:** `gated_delta`, `selective_scan`,
  `selective_scan_each`, `causal_conv1d`
- **Joined:** `store_heads`, `add_rms_norm`, `gated_rms_norm`, `add_gated`,
  `top_k_softmax`, `causal_conv1d_silu`, `gated_delta_rates`
- **Attention can also have** a window, a mask, a score for going nowhere, a limit for its
  scores, a bias by distance, and parts that see ahead, such as pictures in a text
- **Positions:** `rope`, `rope_interleaved`, also with several directions, such as the rows and
  columns of a picture
- **Math:** `add`, `sub`, `mul`, `div`, `affine`, `clamp`, `exp`, `matmul`,
  `sum`, `mean`, `max`, `weighted_sum`, `softmax`
- **Activations:** `silu`, `glu`, `swiglu`, `swiglu_with`, `gelu`, `gelu_tanh`, `relu`, `sigmoid`,
  `tanh`, `softplus`, `xielu`
- **Selection:** `argmax`, `top_k`, `argsort`, `gather`, `masked_fill`, `cat`
- **Tensors:** `reshape`, `transpose`, `slice`, `copy_from`, `index_copy`, `cast`
- **Without waiting:** small copies to the GPU don't wait for it, and
  `Tensor::start_read` reads values while the next work is already queued
- **Float types:** `F32`, `F16`, `BF16`
- **Weights:** also FP8, `I8`, `U8`, `I4`, `U4` and 4-bit floats, with scales

Three models have been run and compared with Hugging Face: Qwen3-0.6B,
Qwen3-30B-A3B in FP8, and gpt-oss-20b in MXFP4.

## Stage 1: before `llm` starts

Done. "New families" is how many of the 58 text-model families added since
October 2025 use something.

- [x] **Quantized weights in `linear`.** `Weight` holds plain or quantized
      values, so model code stays the same for both.
- [x] **Sequences of different lengths in `attention`,** with keys in cache pages
      that are not next to each other. `Pages` describes them. Which request owns
      which page is decided elsewhere.
- [x] **Attention:** keys and values of different sizes (13 new families), heads
      up to 1024, a sliding window (30) and a sink (8)
- [x] **Positions:** `rope` on part of a head (14) and with neighboring pairs (11)
- [x] **Mixture of experts** (41): `grouped_linear` and `argsort`
- [x] **Basic math:** everything on the first version of this list
- [x] **Quantized weights:** FP8, 4-bit floats, and 4-bit and 8-bit integers, with
      a scale for each row, group or block
- [x] **New types:** `U8`, `I8`, `I64` and `F8_E4M3`

`index_add` was on the list and is not needed. `grouped_linear` takes rows in any
order, so its results are already in the right places.

## Stage 2: for the newest models and larger ones

`llm` can start without these.

- [ ] **Sparse attention**, where each position sees only a list of chosen keys.
      13 new families, among them DeepSeek, GLM, Qwen and Mistral. The general
      form is an extra input to `attention`: the positions to look at. How a
      model chooses them stays out.
- [x] **Gated delta attention**, which keeps a fixed-size state instead of a
      growing cache. 10 new families, among them Qwen3.5, Qwen4 and Kimi Linear.
- [x] **`causal_conv1d`**, a short convolution over the last few positions. 16 new
      families, including all of those with gated delta attention.
- [x] **Direct copies from one GPU to another,** without waiting. `tests/devices.rs` checks them
      if there are two.
- [ ] **All GPUs on one layer:** `all_reduce` and `all_gather`.
- [ ] **Building blocks for sampling:** `sort`, `cumsum`, `log_softmax` and random
      numbers. The rules, such as temperature and top-p, stay out.
- [x] **GGUF weight types**, such as `Q8_0` and `Q4_K`. All of them are blocks of 16 or
      32 codes with a scale and a zero, which can be between two codes. Reading the
      files belongs in `gguf`, and sorting their bits in `llm`.
- [ ] **FP8 cache:** `attention` with keys and values stored in 8 bits.

## Speed

- [x] `grouped_linear` and `linear` with quantized weights and few rows, the usual case
      when a server writes text. The kernel `direct` multiplies straight from the codes.
- [x] `grouped_linear` with an optional bias, as `linear` has.
- [ ] A real FP8 matrix product. Today FP8 weights become `BF16` first. Ada and
      later can multiply FP8 directly, but then the inputs must be FP8 too, which
      changes the results a little.
- [ ] `linear` with quantized weights needs memory for the unpacked weight while
      it runs, if cuBLASLt is used. `tensor_core` does not, but is slower.
- [ ] `gated_delta` for one long sequence. Each token waits for the one before it, so
      4096 tokens take 4.3 ms on an RTX A6000. Working on blocks of tokens would turn
      most of it into matrix products.
- [x] `gated_delta` with one new token for each of many sequences. Nearly all the time goes
      into reading and writing the tables, so they can now be `F16`. Two things did not
      help: `BF16` tables, which make later tokens clearly worse, and writing the tables
      only every 8 tokens. That is exact, but repeating the tokens in between took about
      as much time as it saved.
- [ ] `grouped_linear` with `BF16` weights and many rows is about 10% slower than
      sorting and `bmm` in PyTorch. Few rows are faster.
- [ ] `gelu` on large tensors takes twice as long as in PyTorch.
- [ ] `attention` is about 10% slower than PyTorch on an L40S for 4096 tokens.
- [ ] A fast `attention` for more head sizes. Others use the portable version,
      which can be over 100 times slower. Latent attention (576 and 512) is one
      of them. A block of its rows does not fit into the fast memory of a block on
      Ampere GPUs, so it needs another way to split the work.
- [ ] `attention` with heads of 512, as in Gemma 4, takes 5 times as long as with 256,
      where twice as long would be normal. The results of a thread may not fit into its
      registers, but this was not checked.
- [x] Joined functions for operations that always follow each other. Each GPU call costs
      the CPU about 3 µs, nearly all of it in NVIDIA's driver, and the GPU at least two
      more. Qwen3.5-35B-A3B went from about 1,500 calls for each token to 800. A backend
      without a joined kernel runs the single steps instead.
- [x] Few rows: `linear` reads weights as fast as the memory allows, `attention` splits the
      keys into parts from 64 on, and `top_k` shares each long row between blocks.
- [ ] `top_k` with more than 4 results for one long row sorts the whole row. Since blocks
      share the work, `top_k` itself may now be faster. Measure where to switch.
- [ ] Load weights faster: copy them to the GPU in the background, from memory
      that the GPU can read directly.
- [ ] Fast CPU versions. The CPU code is meant for checking results.

## Cards and platforms

- [x] NVIDIA L40S (Ada), Linux x86-64
- [x] NVIDIA RTX A6000 (Ampere)
- [ ] Ampere: A100
- [ ] Hopper: H100, with FlashAttention-3 as the model for a faster `attention`
- [ ] Blackwell: RTX PRO 4000, B200, B300
- [ ] AMD cards through HIP
- [ ] Linux on ARM, and Windows
- [ ] Automatic checks on GitHub that the code compiles on each platform

## What stays out

| Feature | New families | Why | Where |
|---|---|---|---|
| Hyper-connections | 6 | Every maker's version differs. `linear`, `sigmoid`, `sum` and `div` are enough to build them | `llm` |
| Rules that choose experts | 41 | Different in each model | `llm` |
| Rules that choose keys for sparse attention | 13 | Different in each model | `llm` |
| Latent attention as one function | 13 | `linear` and `attention` are enough, once keys and values may differ in size | `llm` |
| A separate embedding for each layer | 4 | `embedding` already does it | `llm` |
| Attention over earlier layers | 1 | One maker | `llm` |
| Temperature, top-p, stop words | | About text, not math | `llm` |
| Cache pages, request queues | | About serving | `llm` or `ollm` |
| Reading weight files | | Not math | `safetensors`, `gguf` |
| Gradients, optimizers | | `nn` runs models and does not train them | |

Not planned, because no new family uses them:

- **Mamba:** 7 older families. Nemotron-H is the most used, at 1% of downloads.
  Add it if someone needs it.
- **ALiBi positions:** 3 older families: Bloom, Falcon and MPT.

## When an item is done

1. It gives the same answer as PyTorch, on the CPU and on the GPU.
2. Every GPU version gives the same answer as the CPU, for each float type and
   for awkward sizes.
3. A model that needs it gives the same output as the reference.
4. If speed is the point, `cargo bench` measures it.

## How this was counted

- **Operations:** by searching the model code in
  [Hugging Face Transformers](https://github.com/huggingface/transformers)
  (commit `4c65d3e`, 28 December 2026). Of the 87 families added since October
  2025, 58 are for text. Image, audio and document models were left out.
- **Downloads:** the 2000 most downloaded text-generation models on the
  [Hugging Face Hub](https://huggingface.co/models?pipeline_tag=text-generation&sort=downloads),
  over the last month. 40% of the downloads do not say what kind of model they
  are, mostly GGUF files. "About half" above refers to the others.
- **Serving:** by reading the code of [vLLM](https://github.com/vllm-project/vllm)
  and [FlashAttention](https://github.com/Dao-AILab/flash-attention), and vLLM's
  notes on [attention](https://docs.vllm.ai/en/latest/design/attention_backends/)
  and the [FP8 cache](https://vllm.ai/blog/fp8-kvcache).

The search looks for names and patterns in the code, so a count can be off by a
few. Some families only support a feature and do not always use it. Closely
related models count as separate families.
