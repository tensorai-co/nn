#include "gpu.h"

// out = x * transpose(weight) + bias, without special instructions.
// Each block computes a 16 x 16 tile. Values pass through shared memory, so
// each is read from the GPU's main memory once per tile.
#define TILE 16
#define DEPTH 64

template <typename T>
NN_FN void load_rows(const T *from, float (*to)[DEPTH], int first, int rows, int start, int dim) {
  for (int i = threadIdx.x; i < TILE * DEPTH; i += blockDim.x) {
    const int row = first + i / DEPTH, at = start + i % DEPTH;
    to[i / DEPTH][i % DEPTH] = row < rows && at < dim ? to_float(from[(int64)row * dim + at]) : 0.0f;
  }
}

#define DEFINE(NAME, T)                                                                         \
  NN_KERNEL nn_linear_##NAME(const T *x, const T *weight, const T *bias, T *out, int count,     \
                             int rows, int dim) {                                               \
    __shared__ float left[TILE][DEPTH], right[TILE][DEPTH];                                     \
    const int m = blockIdx.x * TILE, n = blockIdx.y * TILE;                                     \
    const int i = threadIdx.x / TILE, j = threadIdx.x % TILE;                                   \
    float sum = 0.0f;                                                                           \
    for (int start = 0; start < dim; start += DEPTH) {                                          \
      load_rows(x, left, m, count, start, dim);                                                 \
      load_rows(weight, right, n, rows, start, dim);                                            \
      __syncthreads();                                                                          \
      for (int k = 0; k < DEPTH; k++) sum += left[i][k] * right[j][k];                          \
      __syncthreads();                                                                          \
    }                                                                                           \
    if (m + i < count && n + j < rows) {                                                        \
      if (bias) sum += to_float(bias[n + j]);                                                   \
      out[(int64)(m + i) * rows + n + j] = from_float<T>(sum);                                   \
    }                                                                                           \
  }
NN_FOR_FLOATS(DEFINE)
