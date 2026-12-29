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
#define DEFINE(NAME, T)        \
  DEFINE_TOP_K(NAME, T, 1) \
  DEFINE_TOP_K(eight_##NAME, T, 8)
NN_FOR_FLOATS(DEFINE)
