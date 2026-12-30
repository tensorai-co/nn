#include "gpu.h"

struct Pick {
  float value;
  int index;
};

// The larger value, or the first one if they are equal.
NN_FN Pick better(Pick a, Pick b) {
  if (b.index < 0) return a;
  if (a.index < 0) return b;
  if (a.value != b.value) return a.value > b.value ? a : b;
  return a.index < b.index ? a : b;
}

// The best of what all threads have.
NN_FN Pick best_of_block(Pick best, Pick *shared) {
  shared[threadIdx.x] = best;
  for (int step = blockDim.x / 2; step > 0; step /= 2) {
    __syncthreads();
    if (threadIdx.x < step) shared[threadIdx.x] = better(shared[threadIdx.x], shared[threadIdx.x + step]);
  }
  __syncthreads();
  best = shared[0];
  __syncthreads();
  return best;
}

// The best value that comes after `last` in the order.
template <int STEP, typename T>
NN_FN Pick next_best(const T *row, int size, Pick last, Pick *shared) {
  Pick best = {0.0f, -1};
  for (int start = threadIdx.x * STEP; start < size; start += blockDim.x * STEP) {
    float values[8];
    if (STEP == 8) read_eight(row + start, values);
    else values[0] = to_float(row[start]);
#pragma unroll
    for (int k = 0; k < STEP; k++) {
      const float v = values[k];
      const int i = start + k;
      const bool after = last.index < 0 || v < last.value || (v == last.value && i > last.index);
      if (after && !isnan(v)) best = better(best, {v, i});
    }
  }
  return best_of_block(best, shared);
}

// One block for each row, and one pass over the row for each result.
#define DEFINE_TOP_K(NAME, T, STEP)                                                                  \
  NN_KERNEL nn_top_k_##NAME(const T *x, T *values, int *indices, int size, int count) {  \
    __shared__ Pick shared[256];                                                         \
    const T *row = x + (int64)blockIdx.x * size;                                          \
    Pick last = {0.0f, -1};                                                              \
    for (int k = 0; k < count; k++) {                                                    \
      last = next_best<STEP>(row, size, last, shared);                                         \
      if (threadIdx.x == 0) {                                                            \
        const int64 at = (int64)blockIdx.x * count + k;                                    \
        /* Only NaN is left, which is never picked. */                       \
        const int index = last.index < 0 ? 0 : last.index;                               \
        if (values) values[at] = last.index < 0 ? from_float<T>(NAN) : row[index];       \
        indices[at] = index;                                                             \
      }                                                                                  \
      if (last.index < 0) last = {-INFINITY, size};                                      \
    }                                                                                    \
  }

// With few rows, blocks share the work of each one: `parts` blocks find the best of their
// own piece, and `top_k_join` picks from those.
#define DEFINE_TOP_K_PART(NAME, T, STEP)                                                      \
  NN_KERNEL nn_top_k_part_##NAME(const T *x, Pick *found, int size, int count, int piece) {   \
    __shared__ Pick shared[256];                                                              \
    const int start = blockIdx.y * piece;                                                     \
    const T *row = x + (int64)blockIdx.x * size + start;                                      \
    found += ((int64)blockIdx.x * gridDim.y + blockIdx.y) * count;                            \
    Pick last = {0.0f, -1};                                                                   \
    for (int k = 0; k < count; k++) {                                                         \
      last = next_best<STEP>(row, min(piece, size - start), last, shared);                    \
      const bool missing = last.index < 0;                                                    \
      if (threadIdx.x == 0) found[k] = {missing ? NAN : last.value, start + last.index};      \
      if (missing) last = {-INFINITY, size};                                                  \
    }                                                                                         \
  }

template <typename T>
NN_FN void top_k_join(const T *x, const Pick *found, T *values, int *indices, int size, int count,
                      int parts) {
  __shared__ Pick shared[256];
  x += (int64)blockIdx.x * size;
  found += (int64)blockIdx.x * parts * count;
  Pick last = {0.0f, -1};
  for (int k = 0; k < count; k++) {
    Pick best = {0.0f, -1};
    for (int i = threadIdx.x; i < parts * count; i += blockDim.x) {
      const Pick pick = found[i];
      const bool after = last.index < 0 || pick.value < last.value ||
                         (pick.value == last.value && pick.index > last.index);
      if (after && !isnan(pick.value)) best = better(best, pick);
    }
    last = best_of_block(best, shared);
    if (threadIdx.x == 0) {
      const int64 at = (int64)blockIdx.x * count + k;
      const int index = last.index < 0 ? 0 : last.index;
      if (values) values[at] = last.index < 0 ? from_float<T>(NAN) : x[index];
      indices[at] = index;
    }
    if (last.index < 0) last = {-INFINITY, size};
  }
}

// How many of the `size` values starting at `from` come before the one at place `at`. This
// stops at `limit`. NaN comes last, and earlier places win a tie. `size` is a multiple of 8.
NN_FN int count_before(const float *row, const int *places, int from, int size, float value,
                       int at, int limit) {
  const bool missing = isnan(value);
  int before = 0;
  // Taking 8 at a time saves waiting for each one.
  for (int j = from; j < from + size && before < limit; j += 8) {
    float others[8];
    int others_at[8];
    *(float4 *)others = *(const float4 *)&row[j];
    *(float4 *)&others[4] = *(const float4 *)&row[j + 4];
    if (places) {
      *(int4 *)others_at = *(const int4 *)&places[j];
      *(int4 *)&others_at[4] = *(const int4 *)&places[j + 4];
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      const bool same = missing ? isnan(others[k]) : others[k] == value;
      const bool first = (places ? others_at[k] : j + k) < at;
      before += (missing ? !isnan(others[k]) : others[k] > value) || (same && first);
    }
  }
  return before;
}

// The same for up to FEW_VALUES values. Each thread counts how many others come before its
// own value, which says where it belongs. This happens in groups of 32 first, so that only
// the best ones of each group have to look at the others.
#define FEW_VALUES 512
template <typename T>
NN_FN void top_k_few(const T *x, T *values, float *shares, int *indices, int size, int count) {
  __shared__ __align__(16) float row[FEW_VALUES], best[FEW_VALUES];
  __shared__ __align__(16) int places[FEW_VALUES];
  x += (int64)blockIdx.x * size;
  const int groups = (size + 31) / 32, kept = min((count + 7) / 8 * 8, 32);
  for (int i = threadIdx.x; i < groups * 32; i += blockDim.x) row[i] = i < size ? to_float(x[i]) : NAN;
  __syncthreads();
  for (int i = threadIdx.x; i < groups * 32; i += blockDim.x) {
    const int group = i / 32, before = count_before(row, nullptr, group * 32, 32, row[i], i, kept);
    if (before >= kept) continue;
    best[group * kept + before] = row[i];
    places[group * kept + before] = i;
  }
  __syncthreads();
  const int64 first = (int64)blockIdx.x * count;
  for (int i = threadIdx.x; i < groups * kept; i += blockDim.x) {
    const float value = best[i];
    const int at = places[i], before = count_before(best, places, 0, groups * kept, value, at, count);
    if (before >= count) continue;
    if (values) values[first + before] = x[at];
    if (shares) shares[first + before] = value;
    indices[first + before] = at;
  }
  if (!shares) return;
  // The softmax of the chosen values, which reach everyone through shared memory.
  __syncthreads();
  shares += first;
  for (int i = threadIdx.x; i < count; i += blockDim.x) row[i] = shares[i];
  __syncthreads();
  float sum = 0.0f;
  for (int i = 0; i < count; i++) sum += expf(row[i] - row[0]);
  for (int i = threadIdx.x; i < count; i += blockDim.x) shares[i] = expf(row[i] - row[0]) / sum;
}

#define DEFINE(NAME, T)        \
  NN_KERNEL nn_top_k_few_##NAME(const T *x, T *values, int *indices, int size, int count) { \
    top_k_few(x, values, (float *)nullptr, indices, size, count); \
  } \
  NN_KERNEL nn_top_k_softmax_##NAME(const T *x, float *shares, int *indices, int size, int count) { \
    top_k_few(x, (T *)nullptr, shares, indices, size, count); \
  } \
  NN_KERNEL nn_top_k_join_##NAME(const T *x, const Pick *found, T *values, int *indices, int size, \
                                 int count, int parts) { \
    top_k_join(x, found, values, indices, size, count, parts); \
  } \
  DEFINE_TOP_K_PART(NAME, T, 1) \
  DEFINE_TOP_K_PART(eight_##NAME, T, 8) \
  DEFINE_TOP_K(NAME, T, 1) \
  DEFINE_TOP_K(eight_##NAME, T, 8)
NN_FOR_FLOATS(DEFINE)
