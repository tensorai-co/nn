#include "attention_shape.h"

// Attention without special instructions. One block computes one query row and
// walks over the keys in groups of one key per thread. The largest score so far
// is tracked, and earlier results are scaled down when it grows, so the full
// table of scores is never stored.
template <typename T>
NN_FN void attention(const T *query, const T *key, const T *value, T *out,
                     const unsigned char *mask, const AttentionShape &s) {
  __shared__ float shared[128], weights[128], q[512];
  const int row = blockIdx.x % s.length;
  const int head = blockIdx.x / s.length % s.heads, batch = blockIdx.x / s.length / s.heads;
  const int64 block = batch * s.key_batch + head / (s.heads / s.key_heads) * s.key_head;
  key += block;
  value += block;
  query += (int64)blockIdx.x * s.dim;
  out += (int64)blockIdx.x * s.dim;
  if (mask) mask += batch * s.mask_batch + head * s.mask_head + (int64)row * s.key_length;
  const int seen = s.causal ? row + 1 + s.key_length - s.length : s.key_length;
  const int threads = blockDim.x, me = threadIdx.x;

  for (int i = me; i < s.dim; i += threads) q[i] = to_float(query[i]);
  __syncthreads();

  float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // one for each value this thread owns
  float max = -INFINITY, total = 0.0f;
  for (int start = 0; start < seen; start += threads) {
    const int j = start + me;
    float score = -INFINITY;
    if (j < seen && (!mask || mask[j])) {
      score = 0.0f;
      for (int i = 0; i < s.dim; i++) score += q[i] * to_float(key[(int64)j * s.dim + i]);
      score *= s.scale;
    }
    const float new_max = fmaxf(max, combine(shared, score, Max()));
    if (new_max == -INFINITY) continue;
    const float shrink = max == -INFINITY ? 0.0f : expf(max - new_max);
    const float weight = score == -INFINITY ? 0.0f : expf(score - new_max);
    max = new_max;
    total = total * shrink + combine(shared, weight, Add());
    weights[me] = weight;
    __syncthreads();
    const int group = min(threads, seen - start);
    for (int d = me, n = 0; d < s.dim; d += threads, n++) {
      float sum = 0.0f;
      for (int i = 0; i < group; i++) sum += weights[i] * to_float(value[(int64)(start + i) * s.dim + d]);
      sums[n] = sums[n] * shrink + sum;
    }
    __syncthreads();
  }
  for (int d = me, n = 0; d < s.dim; d += threads, n++)
    out[d] = from_float<T>(total > 0.0f ? sums[n] / total : 0.0f);
}

#define DEFINE(NAME, T)                                                                      \
  NN_KERNEL nn_attention_##NAME(const T *query, const T *key, const T *value, T *out,        \
                                const unsigned char *mask, AttentionShape s) {               \
    attention(query, key, value, out, mask, s);                                              \
  }
NN_FOR_FLOATS(DEFINE)
