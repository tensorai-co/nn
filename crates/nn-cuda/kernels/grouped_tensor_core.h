// Multiplies each row of x by the matrix of its group, with the matrix
// instruction.
//
// Each block computes 128 columns for up to ROWS rows of the same group. `parts`
// and `order` come from `group_parts.h` and say which. Without them there is only
// one matrix. With 32 rows, more warps share the columns, which is faster if there
// are few rows for each matrix.
#pragma once
#include "tensor_core.h"

#define COLUMNS 128
#define DEPTH 32
#define STAGES 4

struct GroupedShape {
  int count;  // rows of the result
  int rows;   // of each matrix
  int dim;
  int block_rows;  // rows for each block without `parts`, at most ROWS
  int each;        // how many rows of the result one row of x has, next to each other
  int padding;
  const void *bias;  // [matrices, rows], or null
};

// Tells a block which rows are its own. The rows of x follow those of the result.
template <int ROWS>
NN_FN void pick_rows(int *picked, const int3 &mine, const int *order, const GroupedShape &s) {
  if (threadIdx.x >= mine.y - mine.x) return;
  const int at = mine.x + threadIdx.x, row = order ? order[at] : at;
  picked[threadIdx.x] = row;
  picked[ROWS + threadIdx.x] = s.each > 1 ? row / s.each : row;
}
// The bias for one value.
template <typename T>
NN_FN float bias_of(const GroupedShape &s, int group, int row) {
  return s.bias ? to_float(((const T *)s.bias)[(int64)group * s.rows + row]) : 0.0f;
}

template <typename T>
using TileRow = T[DEPTH];

// `source` brings the tiles of the matrices to shared memory. Each step starts one
// group of copies, STAGES - 1 steps before its rows of x are needed. When a step
// begins, up to `Source::RUNNING` groups may not have arrived yet.
template <int ROWS, typename T, typename Source>
NN_FN void grouped_linear(const T *x, Source source, const int3 *parts, const int *order, T *out,
                          const GroupedShape &s) {
  extern __shared__ __align__(16) unsigned char shared[];
  typedef T Left[ROWS][DEPTH];
  Left *left = (Left *)shared;
  unsigned char *stages = (unsigned char *)(left + STAGES), *spare = stages + Source::STAGED;
  int *picked = (int *)(spare + Source::SPARE);

  // {first, last, group}
  int3 mine = {(int)blockIdx.x * s.block_rows, 0, 0};
  mine.y = min(mine.x + s.block_rows, s.count);
  if (parts) mine = parts[blockIdx.x];
  const int count = mine.y - mine.x, n = blockIdx.y * COLUMNS;
  const int steps = (s.dim + DEPTH - 1) / DEPTH;
  if (count <= 0) return;
  pick_rows<ROWS>(picked, mine, order, s);
  const bool valid = mine.z >= 0;
  source.pick(s, valid ? mine.z : 0, n);
  __syncthreads();

  // Each warp has 32 rows and WIDTH * 16 columns.
  const int WIDTH = ROWS / 32, ACROSS = COLUMNS / 16 / WIDTH;
  const int warp = threadIdx.x / 32, row = warp / ACROSS * 32, column = warp % ACROSS * WIDTH * 16;
  const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
  const auto start = [&](int step) {
    if (step < steps) {
      const int depth = step * DEPTH;
      start_rows<ROWS>(left[step % STAGES], x, 0, count, depth, s.dim,
                       [&](int i) { return (int64)picked[ROWS + i] * s.dim; });
    }
    source.start(stages, step);
    end_copies();
  };
  for (int step = 0; step < STAGES - 1; step++) start(step);

  float sum[2][WIDTH * 2][4] = {};
  const bool active = row < count && n + column < s.rows;
  for (int step = 0; step < steps; step++) {
    wait_copies<Source::RUNNING>();
    __syncthreads();
    start(step + STAGES - 1);
    TileRow<T> *right = source.ready(stages, spare, step);
    if (!active) continue;
    #pragma unroll
    for (int k = 0; k < DEPTH; k += 16) {
      unsigned a[2][4], b[WIDTH][4];
      #pragma unroll
      for (int i = 0; i < 2; i++) load_left(a[i], left[step % STAGES], row + i * 16, k);
      #pragma unroll
      for (int j = 0; j < WIDTH; j++) load_right(b[j], right, column + j * 16, k);
      #pragma unroll
      for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WIDTH * 2; j++) multiply_add<T>(sum[i][j], a[i], &b[j / 2][j % 2 * 2]);
    }
  }
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    #pragma unroll
    for (int j = 0; j < WIDTH * 2; j++) {
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        const int at = row + i * 16 + r + p / 2 * 8, to = n + column + j * 8 + c + p % 2;
        if (at < count && to < s.rows)
          out[(int64)picked[at] * s.rows + to] =
              from_float<T>(valid ? sum[i][j][p] + bias_of<T>(s, mine.z, to) : NAN);
      }
    }
  }
}
