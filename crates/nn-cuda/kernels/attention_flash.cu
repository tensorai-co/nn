// nn-build: min-target sm_80
//
// Attention with the matrix instruction. The method is that of FlashAttention-2
// (https://arxiv.org/abs/2307.08691).
//
// Each block of 4 warps computes up to ROWS query rows and walks over the keys
// in groups of KEYS. The rows are from all heads that share the keys, if that
// needs fewer blocks. As in the portable version, the largest score so far is
// tracked, so the table of scores is never stored. While the scores of a group
// are computed, its values are on their way from main memory, and after that
// the next keys are.
//
// With few query rows there would be few blocks, and most of the GPU would
// have nothing to do. Then the keys are split into parts with their own
// blocks, and `nn_attention_flash_join` combines the results.
#include "tensor_core.h"

#include <attention_shape.h>

#define WARPS 4
#define NONE (-1e30f)  // lower than any score

// Combines a value over the four threads that share a row.
template <typename F>
NN_FN float across_row(float x, F f) {
  x = f(x, __shfl_xor_sync(0xffffffff, x, 1));
  return f(x, __shfl_xor_sync(0xffffffff, x, 2));
}

// What the sink adds to the total, if the largest score is `max`.
template <typename T>
NN_FN float sink_weight(const AttentionMemory<T> &m, const AttentionShape &s, int64 row, float max) {
  return power_of_two(sink_score(m, s, row) * 1.44269504f - max);
}

// The running result of a warp, which has GROUPS groups of 16 query rows.
// Each thread has two rows of each group.
template <int DIM, int GROUPS>
struct Result {
  float sum[GROUPS][DIM / 8][4];
  float max[GROUPS][2], total[GROUPS][2];
};

// Turns scores into weights, and scales the earlier results to match.
template <int DIM, int GROUPS, int COLUMNS>
NN_FN void softmax(float (&score)[GROUPS][COLUMNS][4], Result<DIM, GROUPS> &result, float scale) {
#pragma unroll
  for (int g = 0; g < GROUPS; g++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float max = result.max[g][h];
#pragma unroll
      for (int j = 0; j < COLUMNS; j++)
        max = fmaxf(max, fmaxf(score[g][j][h * 2], score[g][j][h * 2 + 1]));
      max = across_row(max, Max());
      // If nothing is visible yet, this makes every weight 0.
      const float base = max == NONE ? 0.0f : max * scale;
      const float shrink = power_of_two(result.max[g][h] * scale - base);
      result.max[g][h] = max;

      float added = 0.0f;
#pragma unroll
      for (int j = 0; j < COLUMNS; j++) {
#pragma unroll
        for (int p = h * 2; p < h * 2 + 2; p++) {
          score[g][j][p] = power_of_two(score[g][j][p] * scale - base);
          added += score[g][j][p];
        }
      }
      // Each thread keeps its own share. They are added up at the end.
      result.total[g][h] = result.total[g][h] * shrink + added;
#pragma unroll
      for (int d = 0; d < DIM / 8; d++) {
        result.sum[g][d][h * 2] *= shrink;
        result.sum[g][d][h * 2 + 1] *= shrink;
      }
    }
  }
}

// DIM is the size of the queries and keys, and VALUES that of the values. The instruction
// needs multiples of 16, so other sizes get zeros at the end.
template <int DIM, int VALUES, int ROWS, int KEYS, bool PAGED, typename T>
NN_FN void flash(const AttentionMemory<T> &m, const AttentionShape &s, float *sums, float2 *stats,
                 int part_keys) {
  extern __shared__ __align__(16) unsigned char shared[];
  const int DEPTH = (DIM + 15) / 16 * 16, WIDTH = (VALUES + 15) / 16 * 16;
  typedef T Row[DEPTH];
  typedef T Value[WIDTH];
  Row *q = (Row *)shared, *k = q + ROWS;
  Value *v = (Value *)(k + KEYS);

  const Rows<PAGED> block(m, s, blockIdx.x, gridDim.x);
  const T *key = m.key + block.key, *value = m.value + block.value;

  const int GROUPS = ROWS / WARPS / 16, COLUMNS = KEYS / 8;
  const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
  const int warp_row = threadIdx.x / 32 * GROUPS * 16;
  const int rows = block.count;
  const bool active = warp_row < rows;
  const int begin = block.low(s, block.first) / KEYS * KEYS + blockIdx.y * part_keys;
  const int end = min(block.high(s, block.position(s, rows - 1)), begin + part_keys);
  // Every row of this warp sees all keys between these two.
  const int free_from = block.low(s, block.position(s, min(rows, warp_row + GROUPS * 16) - 1));
  const int free_to = m.mask || m.chosen ? 0 : block.high(s, block.position(s, warp_row));
  const float scale = s.scale * 1.44269504f;  // for powers of 2, not of e

  // Starts copying the rows of a cache from row `from` on.
  const auto start_cache = [&](auto to, const T *cache, int64 stride, int from, int size) {
    start_rows<KEYS>(to, cache, 0, block.key_length - from, 0, size,
                     [&](int i) { return block.slot(s, from + i) * stride; });
  };
  start_rows<ROWS>(q, m.query, 0, rows, 0, DIM, [&](int i) { return block.row(s, i) * DIM; });
  if (begin < end) start_cache(k, key, s.key[2], begin, DIM);
  end_copies();

  Result<WIDTH, GROUPS> result = {};
#pragma unroll
  for (int g = 0; g < GROUPS; g++) result.max[g][0] = result.max[g][1] = NONE;

  for (int start = begin; start < end; start += KEYS) {
    wait_copies<0>();
    __syncthreads();
    start_cache(v, value, s.value[2], start, VALUES);
    end_copies();

    float score[GROUPS][COLUMNS][4] = {};
    if (active) {
#pragma unroll
      for (int d = 0; d < DEPTH; d += 16) {
        unsigned a[GROUPS][4], b[KEYS / 16][4];
#pragma unroll
        for (int g = 0; g < GROUPS; g++) load_left(a[g], q, warp_row + g * 16, d);
#pragma unroll
        for (int j = 0; j < KEYS / 16; j++) load_right(b[j], k, j * 16, d);
#pragma unroll
        for (int g = 0; g < GROUPS; g++)
#pragma unroll
          for (int j = 0; j < COLUMNS; j++)
            multiply_add<T>(score[g][j], a[g], &b[j / 2][j % 2 * 2]);
      }
    }

    wait_copies<0>();
    __syncthreads();
    if (start + KEYS < end) start_cache(k, key, s.key[2], start + KEYS, DIM);
    end_copies();
    if (!active) continue;

    if (s.limit > 0.0f) {
#pragma unroll
      for (int g = 0; g < GROUPS; g++)
#pragma unroll
        for (int j = 0; j < COLUMNS; j++)
#pragma unroll
          for (int p = 0; p < 4; p++) score[g][j][p] = limited(s, score[g][j][p] * s.scale) / s.scale;
    }

    if (m.bias) {
#pragma unroll
      for (int g = 0; g < GROUPS; g++) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const int row = warp_row + g * 16 + r + p / 2 * 8;
          if (row >= rows) continue;
          const int last = block.high(s, block.position(s, row)) - 1;
          const int64 place = block.row(s, row);
#pragma unroll
          for (int j = 0; j < COLUMNS; j++)
            score[g][j][p] += bias_of(m, s, place, last - (start + j * 8 + c + p % 2)) / s.scale;
        }
      }
    }

    // Only the first and last few groups need this, unless each row sees other keys.
    if (start < free_from || start + KEYS > free_to) {
#pragma unroll
      for (int g = 0; g < GROUPS; g++) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const int row = warp_row + g * 16 + r + p / 2 * 8;
          const int position = block.position(s, row);
          const int low = block.low(s, position), high = block.high(s, position);
          const unsigned char *mask = m.mask && row < rows ? block.mask(m, s, row) : nullptr;
          const unsigned char *chosen = m.chosen && row < rows ? block.chosen(m, s, row) : nullptr;
#pragma unroll
          for (int j = 0; j < COLUMNS; j++) {
            const int at = start + j * 8 + c + p % 2;
            if (at < low || at >= high || (mask && !mask[at]) ||
                (chosen && !is_chosen(s, chosen, at)))
              score[g][j][p] = NONE;
          }
        }
      }
    }
    softmax(score, result, scale);

    // The weights are already spread over the threads the way the instruction
    // wants its left side.
#pragma unroll
    for (int j = 0; j < KEYS / 16; j++) {
      unsigned a[GROUPS][4];
#pragma unroll
      for (int g = 0; g < GROUPS; g++) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const float *from = &score[g][j * 2 + p / 2][p % 2 * 2];
          a[g][p] = pack<T>(from[0], from[1]);
        }
      }
#pragma unroll
      for (int d = 0; d < WIDTH; d += 16) {
        unsigned b[4];
        load_right_flipped(b, v, j * 16, d);
#pragma unroll
        for (int g = 0; g < GROUPS; g++) {
          multiply_add<T>(result.sum[g][d / 8], a[g], &b[0]);
          multiply_add<T>(result.sum[g][d / 8 + 1], a[g], &b[2]);
        }
      }
    }
  }
  if (!active) return;

#pragma unroll
  for (int g = 0; g < GROUPS; g++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int row = warp_row + g * 16 + r + h * 8;
      float total = across_row(result.total[g][h], Add());
      if (row >= rows) continue;
      const int64 place = block.row(s, row);
      if (sums) {
        const int64 to = blockIdx.y * s.rows + place;
        if (c == 0) stats[to] = {result.max[g][h] * scale, total};
#pragma unroll
        for (int d = 0; d < VALUES / 8; d++)
          *(float2 *)&sums[to * VALUES + d * 8 + c] = {result.sum[g][d][h * 2],
                                                    result.sum[g][d][h * 2 + 1]};
        continue;
      }
      if (m.sink && total > 0.0f) total += sink_weight(m, s, place, result.max[g][h] * scale);
      const float share = total > 0.0f ? 1.0f / total : 0.0f;
#pragma unroll
      for (int d = 0; d < VALUES / 8; d++)
        *(unsigned *)&m.out[place * VALUES + d * 8 + c] =
            pack<T>(result.sum[g][d][h * 2] * share, result.sum[g][d][h * 2 + 1] * share);
    }
  }
}

// Combines the parts of each row. One block computes one row.
template <typename T>
NN_FN void join(const AttentionMemory<T> &m, const AttentionShape &s, const float *sums,
                const float2 *stats, int parts) {
  const int64 row = blockIdx.x;
  float max = NONE, total = 0.0f;
  for (int i = 0; i < parts; i++)
    if (stats[i * s.rows + row].y > 0.0f) max = fmaxf(max, stats[i * s.rows + row].x);
  for (int i = 0; i < parts; i++)
    total += stats[i * s.rows + row].y * power_of_two(stats[i * s.rows + row].x - max);
  if (m.sink && total > 0.0f) total += sink_weight(m, s, row, max);
  for (int d = threadIdx.x; d < s.value_dim; d += blockDim.x) {
    float sum = 0.0f;
    for (int i = 0; i < parts; i++)
      sum += sums[(i * s.rows + row) * s.value_dim + d] *
             power_of_two(stats[i * s.rows + row].x - max);
    m.out[row * s.value_dim + d] = from_float<T>(total > 0.0f ? sum / total : 0.0f);
  }
}

#define DEFINE_ONE(NAME, T, DIM, VALUES, ROWS, KEYS, PAGED)                                     \
  NN_KERNEL nn_attention_flash_##NAME(AttentionMemory<T> m, AttentionShape s, float *sums,    \
                                      float2 *stats, int part_keys) {                         \
    flash<DIM, VALUES, ROWS, KEYS, PAGED>(m, s, sums, stats, part_keys);                      \
  }
#define DEFINE_DIM(NAME, T, DIM, VALUES, ROWS, KEYS)                                          \
  DEFINE_ONE(NAME##_##DIM##_##VALUES, T, DIM, VALUES, ROWS, KEYS, false)                      \
  DEFINE_ONE(paged_##NAME##_##DIM##_##VALUES, T, DIM, VALUES, ROWS, KEYS, true)
// The same sizes as `FLASH` in the backend. They leave room for two blocks on
// each processor where possible, so that one can work while the other waits.
#define DEFINE(NAME, T)                                                                       \
  DEFINE_DIM(NAME, T, 32, 32, 128, 64)                                                        \
  DEFINE_DIM(NAME, T, 64, 64, 128, 64)                                                        \
  DEFINE_DIM(NAME, T, 72, 72, 128, 64)                                                        \
  DEFINE_DIM(NAME, T, 80, 80, 128, 64)                                                        \
  DEFINE_DIM(NAME, T, 96, 96, 128, 64)                                                        \
  DEFINE_DIM(NAME, T, 128, 128, 64, 64)                                                       \
  DEFINE_DIM(NAME, T, 160, 160, 64, 32)                                                       \
  DEFINE_DIM(NAME, T, 192, 128, 64, 32)                                                       \
  DEFINE_DIM(NAME, T, 192, 192, 64, 32)                                                       \
  DEFINE_DIM(NAME, T, 256, 256, 64, 64)                                                       \
  DEFINE_DIM(NAME, T, 512, 512, 64, 16)                                                       \
  NN_KERNEL nn_attention_flash_join_##NAME(AttentionMemory<T> m, AttentionShape s,            \
                                           const float *sums, const float2 *stats,            \
                                           int parts) {                                       \
    join(m, s, sums, stats, parts);                                                           \
  }
DEFINE(f16, half_t)
DEFINE(bf16, bf16_t)
