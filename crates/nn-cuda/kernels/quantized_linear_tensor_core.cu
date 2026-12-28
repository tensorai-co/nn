// nn-build: min-target sm_80
//
// The codes are copied to shared memory ahead of time, like the values of a
// dense weight. Each tile is turned into values just before it is used.
#include "grouped_tensor_core.h"

#include <quantized.h>

template <int FORMAT, typename T>
struct Quantized {
  static const int WIDTH = DEPTH * Code<FORMAT>::BITS / 8;  // bytes in a row of a tile
  static const int STAGE = COLUMNS * WIDTH, SPARE = COLUMNS * DEPTH * sizeof(T);
  Codes weight;
  int group, first;
  // For the two parts of a tile that this thread turns into values: the scale in
  // use, the column where it ends, and the bits of the next one.
  int64 at[2];
  int end[2];
  float scale[2], zero[2];
  unsigned next[2];

  NN_FN Quantized(const Codes &codes) : weight(codes) {}

  NN_FN void pick(const GroupedShape &, int new_group, int n) {
    group = new_group;
    first = n;
    #pragma unroll
    for (int turn = 0; turn < 2; turn++) {
      const int row = first + part_row(turn);
      if (row >= weight.rows) continue;
      // One before the first, which `ready` then moves to.
      at[turn] = weight.scale_row(group, row) - 1;
      end[turn] = 0;
      next[turn] = weight.scale_bits(at[turn] + 1);
    }
  }
  NN_FN static int part_row(int turn) { return (threadIdx.x + turn * 256) / (DEPTH / 8); }
  // Goes on to the scale of a column, which is never left of the last one.
  NN_FN void move_to(int turn, int column) {
    if (column < end[turn]) return;
    at[turn]++;
    end[turn] += weight.block_columns;
    while (column >= end[turn]) {
      at[turn]++;
      end[turn] += weight.block_columns;
      next[turn] = weight.scale_bits(at[turn]);
    }
    scale[turn] = weight.scale_from(next[turn]);
    zero[turn] = weight.zero(at[turn]);
    if (end[turn] < weight.dim) next[turn] = weight.scale_bits(at[turn] + 1);
  }
  NN_FN void start(unsigned char *stage, int depth) {
    const int64 bytes = weight.dim * Code<FORMAT>::BITS / 8;
    const unsigned char *matrix = weight.codes + (int64)group * weight.rows * bytes;
    const int start = depth * Code<FORMAT>::BITS / 8;
    for (int i = threadIdx.x; i < COLUMNS * WIDTH / 16; i += blockDim.x) {
      const int row = i / (WIDTH / 16), at = i % (WIDTH / 16) * 16;
      if (first + row < weight.rows && start + at < bytes)
        start_copy(stage + row * WIDTH + at, matrix + (first + row) * bytes + start + at);
    }
  }
  NN_FN TileRow<T> *ready(unsigned char *stage, unsigned char *spare, int depth) {
    TileRow<T> *tile = (TileRow<T> *)spare;
    #pragma unroll
    for (int turn = 0; turn < COLUMNS * DEPTH / 8 / 256; turn++) {
      const int row = part_row(turn), column = threadIdx.x % (DEPTH / 8) * 8;
      uint4 *to = (uint4 *)part(tile, row, column);
      if (first + row >= weight.rows || depth + column >= weight.dim) {
        *to = {0, 0, 0, 0};
        continue;
      }
      move_to(turn, depth + column);
      float v[8];
      Code<FORMAT>::eight(stage + row * WIDTH, column, v);
      #pragma unroll
      for (int k = 0; k < 8; k++) v[k] = (v[k] - zero[turn]) * scale[turn];
      *to = {pack<T>(v[0], v[1]), pack<T>(v[2], v[3]), pack<T>(v[4], v[5]), pack<T>(v[6], v[7])};
    }
    __syncthreads();
    return tile;
  }
};

#define DEFINE_FORMAT(FORMAT_NAME, FORMAT, NAME, T)                                         \
  NN_KERNEL nn_quantized_linear_tensor_core_##FORMAT_NAME##_##NAME(                         \
      const T *x, Codes weight, const int *groups, const int *order, T *out,                \
      GroupedShape s) {                                                                     \
    grouped_linear(x, Quantized<FORMAT, T>(weight), groups, order, out, s);                 \
  }
#define DEFINE(NAME, T) NN_FOR_FORMATS(DEFINE_FORMAT, NAME, T)
DEFINE(f16, half_t)
DEFINE(bf16, bf16_t)
