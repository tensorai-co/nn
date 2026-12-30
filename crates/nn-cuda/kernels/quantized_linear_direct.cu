// nn-build: min-target sm_80
//
// Products with quantized weights that read as little as possible. With few rows of
// x, nearly all the time goes into reading the weight from memory. The method is
// close to that of Marlin (https://arxiv.org/abs/2408.11743).
//
// - Codes travel to shared memory ahead of time, and each thread turns them into its
//   piece of the matrix in registers. The values never go through shared memory.
// - All warps of a block share its columns, so up to 128 rows need one read.
// - Neighboring blocks work on the same rows of x, which are often still in the cache
//   then.
// - Small matrices are cut into slices along the columns of x, so that there are blocks
//   for the whole GPU. `nn_sum_slices` adds up their results.
#include "grouped_tensor_core.h"

#include <quantized.h>

// How many scales of each row are copied together. The steps of a slice are a multiple.
#define SCALES 8

// Takes byte i of the result from byte `select >> 4 * i & 7` of low and high.
NN_FN unsigned pick_bytes(unsigned low, unsigned high, unsigned select) {
  unsigned to;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(to) : "r"(low), "r"(high), "r"(select));
  return to;
}
// The eight sizes of a 4-bit float times a power of two, as BF16: all low bytes, and all
// high bytes. This turns four codes into values at once, without computing with floats.
struct FloatTable {
  unsigned low[2], high[2];

  NN_FN void set(unsigned scale) {
    const unsigned by = (scale - 0x3f80) * 0x10001;  // for two values at once
    // 0 and 0.5, 1 and 1.5, 2 and 3, 4 and 6
    const unsigned a = 0x3f000000 + (by & 0xffff0000), b = 0x3fc03f80 + by;
    const unsigned c = 0x40404000 + by, d = 0x40c04080 + by;
    low[0] = pick_bytes(a, b, 0x6420);
    high[0] = pick_bytes(a, b, 0x7531);
    low[1] = pick_bytes(c, d, 0x6420);
    high[1] = pick_bytes(c, d, 0x7531);
  }
  // Four codes, one in each half byte of the lowest 16 bits, become two pairs.
  NN_FN void values(unsigned codes, unsigned *to) const {
    const unsigned at = codes & 0x7777;
    unsigned signs = codes & 0x8888;
    signs = (signs | signs << 8) & 0x00880088;
    signs = (signs | signs << 4) & 0x08080808;
    const unsigned l = pick_bytes(low[0], low[1], at);
    const unsigned h = pick_bytes(high[0], high[1], at) | signs << 4;
    to[0] = pick_bytes(l, h, 0x5140);
    to[1] = pick_bytes(l, h, 0x7362);
  }
};

// FEW: at most one scale for 32 columns. Each thread loads its own ones early.
// MANY_SCALES: a scale of 2 bytes for every 32 columns. They travel like the codes.
// POWERS: the same, and all are powers of two in BF16.
enum { FEW, MANY_SCALES, POWERS };

template <int FORMAT, int KIND, int ROWS, typename T>
NN_FN void direct(const T *x, const Codes &w, const int3 *parts, const int *order, T *out,
                  float *sums, const GroupedShape &s) {
  const bool MANY = KIND != FEW;
  // One piece of the codes in each row has the columns for TOGETHER steps. Each piece
  // starts at least 4 steps before it is needed.
  const int BITS = Code<FORMAT>::BITS, PIECE = 64, TOGETHER = PIECE * 8 / BITS / DEPTH;
  const int AHEAD = 4 / TOGETHER, PIECES = AHEAD + 1;
  // Large tiles of x would not leave room for a second block with four of them.
  const int TILES = ROWS > 64 ? 3 : 4;
  extern __shared__ __align__(16) unsigned char shared[];
  typedef T Left[ROWS][DEPTH];
  Left *left = (Left *)shared;
  unsigned char *codes = (unsigned char *)(left + TILES);
  unsigned short *scales = (unsigned short *)(codes + PIECES * COLUMNS * PIECE);
  int *picked = (int *)(scales + (MANY ? 2 * COLUMNS * SCALES : 0));

  // {first, last, group}
  int3 mine = {(int)blockIdx.y * s.block_rows, 0, 0};
  mine.y = min(mine.x + s.block_rows, s.count);
  if (parts) mine = parts[blockIdx.y];
  const int count = mine.y - mine.x;
  if (count <= 0) return;
  pick_rows<ROWS>(picked, mine, order, s);
  const bool valid = mine.z >= 0;
  const int group = valid ? mine.z : 0;
  const int across = (s.rows + COLUMNS - 1) / COLUMNS, slices = gridDim.x / across;
  const int slice = blockIdx.x / across, n = blockIdx.x % across * COLUMNS;
  const int all = (s.dim + DEPTH - 1) / DEPTH;
  const int length = (all + slices * SCALES - 1) / (slices * SCALES) * SCALES;
  const int begin = min(slice * length, all), end = min(begin + length, all);
  __syncthreads();

  // Each warp has all rows and 16 columns, in two halves.
  const int DOWN = ROWS / 16, column = threadIdx.x / 32 * 16;
  const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
  const auto piece = [&](int step) { return codes + step / TOGETHER % PIECES * COLUMNS * PIECE; };
  const auto scale_piece = [&](int step) { return scales + step / SCALES % 2 * COLUMNS * SCALES; };
  // `code_at` and `scale_at`, but with one address for each piece.
  const int bytes = s.dim * BITS / 8, columns = min(COLUMNS, s.rows - n);
  const int64 above = (int64)group * s.rows + n;
  const bool prepared = w.order >= ORDER_CODES, prepared_scales = w.order >= ORDER_SCALES;
  const auto start_codes = [&](int step) {
    if (step >= end) return;
    const int first = step / TOGETHER * PIECE, width = min(PIECE, bytes - first);
    const unsigned char *from = w.codes + above * bytes + (int64)first * (prepared ? columns : 1);
    const int next = prepared ? width : bytes;
    for (int i = threadIdx.x; i < COLUMNS * PIECE / 16; i += blockDim.x) {
      const int row = i / (PIECE / 16), at = i % (PIECE / 16) * 16;
      if (row < columns && at < width)
        start_copy(piece(step) + row * PIECE + at, from + (int64)row * next + at);
    }
  };
  const auto start_scales = [&](int step) {
    if (step >= end) return;
    const int width = min(SCALES, all - step), next = prepared_scales ? width : all;
    const unsigned short *from = (const unsigned short *)w.scales + above * all +
                                 (int64)step * (prepared_scales ? columns : 1);
    for (int i = threadIdx.x; i < COLUMNS * SCALES / 2; i += blockDim.x) {
      const int row = i / (SCALES / 2), at = i % (SCALES / 2) * 2;
      if (row < columns && at < width)
        start_copy_4(scale_piece(step) + row * SCALES + at, from + (int64)row * next + at);
    }
  };
  const auto start_left = [&](int step) {
    if (step < end)
      start_rows<ROWS>(left[step % TILES], x, 0, count, step * DEPTH, s.dim,
                       [&](int i) { return (int64)picked[ROWS + i] * s.dim; });
  };

  // For the two halves: where the scales of this thread's row are, the one in use, and
  // the next one, for which the thread only waits when it needs it.
  const int per_scale = MANY ? 1 : (w.block_columns + DEPTH - 1) / DEPTH;
  int64 factors[2];
  float scale[2], next[2], zero[2] = {}, next_zero[2] = {};
  const auto load_scale = [&](int j, int index) {
    next[j] = w.scale(factors[j] + index);
    if (FORMAT != CODE_F8E4M3 && FORMAT != CODE_F4E2M1) next_zero[j] = w.zero(factors[j] + index);
  };
  if (!MANY)
    #pragma unroll
    for (int j = 0; j < 2; j++) {
      factors[j] = w.scale_row(group, min(n + column + j * 8 + r, s.rows - 1));
      if (begin < end) load_scale(j, begin / per_scale);
    }

  #pragma unroll
  for (int i = 0; i < AHEAD; i++) start_codes(begin + i * TOGETHER);
  if (MANY) start_scales(begin);
  for (int i = 0; i < TILES - 1; i++) {
    start_left(begin + i);
    end_copies();
  }

  float sum[DOWN][2][4] = {};
  const bool active = n + column < s.rows;
  for (int step = begin; step < end; step++) {
    wait_copies<TILES - 2>();
    __syncthreads();
    start_left(step + TILES - 1);
    if (step % TOGETHER == 0) start_codes(step + AHEAD * TOGETHER);
    if (MANY && step % SCALES == 0) start_scales(step + SCALES);
    end_copies();
    if (!active) continue;
    FloatTable table[2];
    if (MANY) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const unsigned bits = scale_piece(step)[(column + j * 8 + r) * SCALES + step % SCALES];
        if (KIND == POWERS)
          table[j].set(bits);
        else
          scale[j] = w.scale_from(bits);
      }
    } else if (step == begin || step % per_scale == 0) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        scale[j] = next[j];
        zero[j] = next_zero[j];
        if ((step / per_scale + 1) * per_scale < all) load_scale(j, step / per_scale + 1);
      }
    }
    #pragma unroll
    for (int k = 0; k < DEPTH; k += 16) {
      unsigned a[DOWN][4], b[2][2];
      #pragma unroll
      for (int i = 0; i < DOWN; i++) load_left(a[i], left[step % TILES], i * 16, k);
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const unsigned char *from = piece(step) + (column + j * 8 + r) * PIECE +
                                    (step % TOGETHER * DEPTH + k) * BITS / 8;
        if (KIND == POWERS) {
          const uint2 word = *(const uint2 *)from;
          table[j].values((word.x >> c * 4 & 255) | (word.y >> c * 4 & 255) << 8, b[j]);
          continue;
        }
        const auto pair = [&](int at) {
          unsigned both = BITS == 8 ? *(const unsigned short *)(from + at)
                                    : *(const unsigned *)(from + at / 8 * 4) >> at % 8 * 4;
          const auto value = [&](unsigned code) {
            return (Code<FORMAT>::fast_value(code & ((1 << BITS) - 1)) - zero[j]) * scale[j];
          };
          return pack<T>(value(both), value(both >> BITS));
        };
        b[j][0] = pair(c);
        b[j][1] = pair(c + 8);
      }
      #pragma unroll
      for (int i = 0; i < DOWN; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) multiply_add<T>(sum[i][j], a[i], b[j]);
    }
  }
  #pragma unroll
  for (int i = 0; i < DOWN; i++)
    #pragma unroll
    for (int j = 0; j < 2; j++)
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        const int at = i * 16 + r + p / 2 * 8, to = n + column + j * 8 + c + p % 2;
        if (at >= count || to >= s.rows) continue;
        float value = valid ? sum[i][j][p] : NAN;
        if (slice == 0) value += bias_of<T>(s, group, to);
        const int64 place = (int64)picked[at] * s.rows + to;
        if (sums)
          sums[(int64)slice * s.count * s.rows + place] = value;
        else
          out[place] = from_float<T>(value);
      }
}

// Adds up the slices of `count` values.
template <typename T>
NN_FN void sum_slices(const float *sums, T *out, int64 count, int slices) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    float sum = 0.0f;
    for (int j = 0; j < slices; j++) sum += sums[j * count + i];
    out[i] = from_float<T>(sum);
  }
}

#define DEFINE_ROWS(FORMAT_NAME, FORMAT, KIND, ROWS, NAME, T)                             \
  NN_KERNEL nn_quantized_linear_direct_##FORMAT_NAME##_##ROWS##_##NAME(                   \
      const T *x, Codes weight, const int3 *parts, const int *order, T *out, float *sums, \
      GroupedShape s) {                                                                   \
    direct<FORMAT, KIND, ROWS>(x, weight, parts, order, out, sums, s);                    \
  }
#define DEFINE_KIND(FORMAT_NAME, FORMAT, KIND, NAME, T)  \
  DEFINE_ROWS(FORMAT_NAME, FORMAT, KIND, 16, NAME, T)    \
  DEFINE_ROWS(FORMAT_NAME, FORMAT, KIND, 32, NAME, T)    \
  DEFINE_ROWS(FORMAT_NAME, FORMAT, KIND, 64, NAME, T)    \
  DEFINE_ROWS(FORMAT_NAME, FORMAT, KIND, 128, NAME, T)
#define DEFINE_FEW(FORMAT_NAME, FORMAT, NAME, T) DEFINE_KIND(FORMAT_NAME, FORMAT, FEW, NAME, T)
#define DEFINE(NAME, T)                                                                \
  NN_FOR_FORMATS(DEFINE_FEW, NAME, T)                                                  \
  DEFINE_KIND(i4_many, CODE_I4, MANY_SCALES, NAME, T)                                  \
  DEFINE_KIND(u4_many, CODE_U4, MANY_SCALES, NAME, T)                                  \
  DEFINE_KIND(f4e2m1_many, CODE_F4E2M1, MANY_SCALES, NAME, T)                          \
  NN_KERNEL nn_sum_slices_##NAME(const float *sums, T *out, int64 count, int slices) { \
    sum_slices(sums, out, count, slices);                                              \
  }
DEFINE(f16, half_t)
DEFINE(bf16, bf16_t)
DEFINE_KIND(f4e2m1_powers, CODE_F4E2M1, POWERS, bf16, bf16_t)
