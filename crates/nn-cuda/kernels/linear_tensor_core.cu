// nn-build: min-target sm_80
//
// out = x * transpose(weight) with the matrix instruction.
//
// Each block computes a 128 x 128 tile with 8 warps, and each warp has 64 rows
// and 32 columns of it. While one piece is computed, the next ones are already
// on their way from main memory.
#include "tensor_core.h"

#define TILE 128
#define DEPTH 32
#define STAGES 4

template <typename T>
NN_FN void linear(const T *x, const T *weight, T *out, int count, int rows, int dim) {
  extern __shared__ __align__(16) unsigned char shared[];
  typedef T Tile[TILE][DEPTH];
  Tile *left = (Tile *)shared, *right = left + STAGES;
  const int m = blockIdx.x * TILE, n = blockIdx.y * TILE;
  const int warp = threadIdx.x / 32, row = warp / 4 * 64, column = warp % 4 * 32;
  const bool active = m + row < count && n + column < rows;
  const int steps = (dim + DEPTH - 1) / DEPTH;

  const auto start = [&](int step) {
    if (step < steps) {
      start_tile<TILE, DEPTH>(left[step % STAGES], x, m, count, step * DEPTH, dim);
      start_tile<TILE, DEPTH>(right[step % STAGES], weight, n, rows, step * DEPTH, dim);
    }
    end_copies();
  };
  for (int step = 0; step < STAGES - 1; step++) start(step);

  float sum[4][4][4] = {};
  for (int step = 0; step < steps; step++) {
    wait_copies<STAGES - 2>();
    __syncthreads();
    // The place of the step before this one is free now.
    start(step + STAGES - 1);
    if (!active) continue;
    #pragma unroll
    for (int k = 0; k < DEPTH; k += 16) {
      unsigned a[4][4], b[2][4];
      #pragma unroll
      for (int i = 0; i < 4; i++) load_left(a[i], left[step % STAGES], row + i * 16, k);
      #pragma unroll
      for (int j = 0; j < 2; j++) load_right(b[j], right[step % STAGES], column + j * 16, k);
      #pragma unroll
      for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) multiply_add<T>(sum[i][j], a[i], &b[j / 2][j % 2 * 2]);
    }
  }
  if (!active) return;

  const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        const int to_row = m + row + i * 16 + r + p / 2 * 8;
        const int to_column = n + column + j * 8 + c + p % 2;
        if (to_row < count && to_column < rows)
          out[(int64)to_row * rows + to_column] = from_float<T>(sum[i][j][p]);
      }
    }
  }
}

#define DEFINE(NAME, T)                                                                    \
  NN_KERNEL nn_linear_tensor_core_##NAME(const T *x, const T *weight, T *out, int count,   \
                                         int rows, int dim) {                              \
    linear(x, weight, out, count, rows, dim);                                              \
  }
DEFINE(f16, half_t)
DEFINE(bf16, bf16_t)
