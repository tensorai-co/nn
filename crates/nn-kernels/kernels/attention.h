#include "attention_shape.h"

// Attention without special instructions. One block computes one query row and
// walks over the keys in groups of one key per thread. The largest score so far
// is tracked, and earlier results are scaled down when it grows, so the full
// table of scores is never stored.
#define THREADS 128
#define LARGEST 1024  // `LARGEST_HEAD` in the backend

template <bool PAGED, typename T>
NN_FN void attention(const AttentionMemory<T> &m, const AttentionShape &s) {
  __shared__ float shared[THREADS], weights[THREADS], q[LARGEST];
  const Rows<PAGED> rows(m, s, blockIdx.x, gridDim.x);
  const T *query = m.query + rows.before * s.dim, *key = m.key + rows.key;
  const T *value = m.value + rows.value;
  const unsigned char *mask = m.mask ? rows.mask(m, s, 0) : nullptr;
  const unsigned char *chosen = m.chosen ? rows.chosen(m, s, 0) : nullptr;
  const int me = threadIdx.x, end = rows.high(s, rows.first);

  for (int i = me; i < s.dim; i += THREADS) q[i] = to_float(query[i]);
  __syncthreads();

  float sums[LARGEST / THREADS] = {};  // one for each value this thread owns
  float max = -INFINITY, total = 0.0f;
  for (int start = rows.low(s, rows.first); start < end; start += THREADS) {
    const int j = start + me;
    const bool visible = j < end && (!mask || mask[j]) && (!chosen || is_chosen(s, chosen, j));
    const int64 slot = visible ? rows.slot(s, j) : 0;
    float score = -INFINITY;
    if (visible) {
      score = 0.0f;
      for (int i = 0; i < s.dim; i++) score += q[i] * to_float(key[slot * s.key[2] + i]);
      score = limited(s, score * s.scale);
      if (m.bias) score += bias_of(m, s, rows.before, end - 1 - j);
    }
    const float new_max = fmaxf(max, combine(shared, score, Max()));
    if (new_max == -INFINITY) continue;
    const float shrink = max == -INFINITY ? 0.0f : expf(max - new_max);
    const float weight = score == -INFINITY ? 0.0f : expf(score - new_max);
    max = new_max;
    total = total * shrink + combine(shared, weight, Add());
    weights[me] = weight;
    __syncthreads();
    const int group = min(THREADS, end - start);
    float added[LARGEST / THREADS] = {};
    for (int i = 0; i < group; i++) {
      const T *from = value + rows.slot(s, start + i) * s.value[2];
      for (int d = me, n = 0; d < s.value_dim; d += THREADS, n++)
        added[n] += weights[i] * to_float(from[d]);
    }
    for (int n = 0; n < LARGEST / THREADS; n++) sums[n] = sums[n] * shrink + added[n];
    __syncthreads();
  }
  if (m.sink && total > 0.0f) total += expf(sink_score(m, s, rows.before) - max);
  for (int d = me, n = 0; d < s.value_dim; d += THREADS, n++)
    m.out[rows.before * s.value_dim + d] = from_float<T>(total > 0.0f ? sums[n] / total : 0.0f);
}

#define DEFINE(NAME, T)                                                          \
  NN_KERNEL nn_attention_##NAME(AttentionMemory<T> m, AttentionShape s) {        \
    attention<false>(m, s);                                                      \
  }                                                                              \
  NN_KERNEL nn_attention_paged_##NAME(AttentionMemory<T> m, AttentionShape s) {  \
    attention<true>(m, s);                                                       \
  }
NN_FOR_FLOATS(DEFINE)
