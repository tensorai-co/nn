// Multiplies each row of x by the matrix that `groups` picks for it, with the
// matrix instruction. Without `groups` there is only one matrix.
//
// `order` lists the rows of x sorted by group. Each block takes up to 64 rows
// from that list and computes 128 columns for them, one group at a time.
#pragma once
#include "tensor_core.h"

#define ROWS 64
#define COLUMNS 128
#define DEPTH 32
#define STAGES 4

struct GroupedShape {
  int count;   // rows of x
  int groups;  // matrices
  int rows;    // of each matrix
  int dim;
  int block_rows;  // rows of x for each block, at most `ROWS`
};

template <typename T>
using TileRow = T[DEPTH];

// `source` brings the tiles of the matrices to shared memory.
template <typename T, typename Source>
NN_FN void grouped_linear(const T *x, Source source, const int *groups, const int *order, T *out,
                          const GroupedShape &s) {
  extern __shared__ __align__(16) unsigned char shared[];
  typedef T Left[ROWS][DEPTH];
  Left *left = (Left *)shared;
  unsigned char *stages = (unsigned char *)(left + STAGES), *spare = stages + STAGES * Source::STAGE;
  int *picked = (int *)(spare + Source::SPARE), *group_of = picked + ROWS;

  const int m = blockIdx.x * s.block_rows, n = blockIdx.y * COLUMNS;
  const int count = min(s.block_rows, s.count - m), steps = (s.dim + DEPTH - 1) / DEPTH;
  if (threadIdx.x < count) {
    const int row = order ? order[m + threadIdx.x] : m + threadIdx.x;
    picked[threadIdx.x] = row;
    group_of[threadIdx.x] = groups ? groups[row] : 0;
  }
  __syncthreads();

  // Each warp has 32 rows and 32 columns.
  const int warp = threadIdx.x / 32, row = warp / 4 * 32, column = warp % 4 * 32;
  const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
  for (int first = 0, last; first < count; first = last) {
    const int group = group_of[first];
    for (last = first + 1; last < count && group_of[last] == group;) last++;
    const bool valid = group >= 0 && group < s.groups;
    source.pick(s, valid ? group : 0, n);

    const auto start = [&](int step) {
      if (step < steps) {
        const int depth = step * DEPTH;
        start_rows<ROWS>(left[step % STAGES], x, first, last, depth, s.dim,
                         [&](int i) { return (int64)picked[i] * s.dim; });
        source.start(stages + step % STAGES * Source::STAGE, depth);
      }
      end_copies();
    };
    for (int step = 0; step < STAGES - 1; step++) start(step);

    float sum[2][4][4] = {};
    const bool active = row < last && row + 32 > first && n + column < s.rows;
    for (int step = 0; step < steps; step++) {
      wait_copies<STAGES - 2>();
      __syncthreads();
      start(step + STAGES - 1);
      TileRow<T> *right = source.ready(stages + step % STAGES * Source::STAGE, spare, step * DEPTH);
      if (!active) continue;
      #pragma unroll
      for (int k = 0; k < DEPTH; k += 16) {
        unsigned a[2][4], b[2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) load_left(a[i], left[step % STAGES], row + i * 16, k);
        #pragma unroll
        for (int j = 0; j < 2; j++) load_right(b[j], right, column + j * 16, k);
        #pragma unroll
        for (int i = 0; i < 2; i++)
          #pragma unroll
          for (int j = 0; j < 4; j++) multiply_add<T>(sum[i][j], a[i], &b[j / 2][j % 2 * 2]);
      }
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
          const int at = row + i * 16 + r + p / 2 * 8, to = n + column + j * 8 + c + p % 2;
          if (at >= first && at < last && to < s.rows)
            out[(int64)picked[at] * s.rows + to] = from_float<T>(valid ? sum[i][j][p] : NAN);
        }
      }
    }
    // The next group uses the same shared memory.
    wait_copies<0>();
    __syncthreads();
  }
}
