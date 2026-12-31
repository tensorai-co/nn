#include "gpu.h"

// x is [batch, heads, length, dim] with any strides between its rows. The
// first 2 * `pairs` values of each row turn, and the rest are copied. With several
// directions, `positions` has a row for each of them, and so has `frequencies`.
struct RopeShape {
  int64 strides[3];
  int positions;  // 1, or as many as batches
  int heads;
  int length;
  int half;
  int pairs;
  int interleaved;
  int directions;
  int unused;
};

#define DEFINE(NAME, T)                                                                     \
  NN_KERNEL nn_rope_##NAME(const T *x, const int *positions, const float *frequencies,      \
                           T *out, int64 count, RopeShape s) {                               \
    for (int64 i = first_item(); i < count; i += item_step()) {                              \
      const int at = i % s.half;                                                            \
      const int64 row = i / s.half;                                                          \
      const int length = row % s.length, head = row / s.length % s.heads;                   \
      const int64 batch = row / s.length / s.heads;                                          \
      const bool turns = at < s.pairs, halves = turns && !s.interleaved;                    \
      const int first = halves ? at : 2 * at, second = halves ? at + s.pairs : first + 1;   \
      const T *from = x + batch * s.strides[0] + head * s.strides[1] + length * s.strides[2]; \
      T *to = out + row * 2 * s.half;                                                       \
      if (!turns) {                                                                         \
        to[first] = from[first];                                                            \
        to[second] = from[second];                                                          \
        continue;                                                                           \
      }                                                                                     \
      const int place = batch % s.positions * s.length + length;                            \
      float angle = positions[place] * frequencies[at];                                     \
      for (int k = 1; k < s.directions; k++) {                                              \
        angle += positions[place + k * s.length] * frequencies[at + k * s.pairs];           \
      }                                                                                     \
      float sin, cos;                                                                       \
      sincosf(angle, &sin, &cos);                                                           \
      const float a = to_float(from[first]), b = to_float(from[second]);                    \
      to[first] = from_float<T>(a * cos - b * sin);                                         \
      to[second] = from_float<T>(b * cos + a * sin);                                        \
    }                                                                                       \
  }                                                                                          \
  /* For halves where all values turn. `count` and `half` count groups of 8 pairs. */       \
  NN_KERNEL nn_rope_eight_##NAME(const T *x, const int *positions, const float *frequencies, \
                                 T *out, int64 count, RopeShape s) {                         \
    for (int64 i = first_item(); i < count; i += item_step()) {                              \
      const int at = i % s.half * 8;                                                        \
      const int64 row = i / s.half;                                                          \
      const int length = row % s.length, head = row / s.length % s.heads;                   \
      const int64 batch = row / s.length / s.heads;                                          \
      const T *from = x + batch * s.strides[0] + head * s.strides[1] + length * s.strides[2]; \
      T *to = out + row * 2 * s.pairs + at;                                                 \
      const int position = positions[batch % s.positions * s.length + length];              \
      float a[8], b[8];                                                                     \
      read_eight(from + at, a);                                                             \
      read_eight(from + at + s.pairs, b);                                                   \
      _Pragma("unroll") for (int k = 0; k < 8; k++) {                                       \
        float sin, cos;                                                                     \
        sincosf(position * frequencies[at + k], &sin, &cos);                                \
        const float first = a[k];                                                           \
        a[k] = first * cos - b[k] * sin;                                                    \
        b[k] = b[k] * cos + first * sin;                                                    \
      }                                                                                     \
      write_eight(to, a);                                                                   \
      write_eight(to + s.pairs, b);                                                         \
    }                                                                                       \
  }
NN_FOR_FLOATS(DEFINE)
