#include "gpu.h"

// x is [batch, heads, length, dim]. Value i turns together with i + dim / 2.
#define DEFINE(NAME, T)                                                                  \
  NN_KERNEL nn_rope_##NAME(const T *x, const int *positions, const float *frequencies,   \
                           T *out, int64 pairs, int batches, int heads, int length,       \
                           int half) {                                                   \
    for (int64 i = first_item(); i < pairs; i += item_step()) {                           \
      const int at = i % half;                                                           \
      const int64 row = i / half;                                                         \
      const int64 batch = row / ((int64)heads * length) % batches;                         \
      const float angle = positions[batch * length + row % length] * frequencies[at];    \
      float sin, cos;                                                                    \
      sincosf(angle, &sin, &cos);                                                        \
      const int64 left = row * 2 * half + at;                                             \
      const float a = to_float(x[left]), b = to_float(x[left + half]);                   \
      out[left] = from_float<T>(a * cos - b * sin);                                      \
      out[left + half] = from_float<T>(b * cos + a * sin);                               \
    }                                                                                    \
  }
NN_FOR_FLOATS(DEFINE)
