// nn-build: min-target sm_80
#include "grouped_tensor_core.h"

template <typename T>
struct Dense {
  static const int RUNNING = STAGES - 2;
  static const int STAGED = STAGES * COLUMNS * DEPTH * sizeof(T), SPARE = 0;
  const T *weight, *matrix;
  int first, rows, dim;

  NN_FN void pick(const GroupedShape &s, int group, int n) {
    matrix = weight + (int64)group * s.rows * s.dim;
    first = n;
    rows = s.rows;
    dim = s.dim;
  }
  NN_FN TileRow<T> *tile(unsigned char *stages, int step) {
    return (TileRow<T> *)stages + step % STAGES * COLUMNS;
  }
  NN_FN void start(unsigned char *stages, int step) {
    if (step * DEPTH < dim) start_tile<COLUMNS, DEPTH>(tile(stages, step), matrix, first, rows, step * DEPTH, dim);
  }
  NN_FN TileRow<T> *ready(unsigned char *stages, unsigned char *, int step) {
    return tile(stages, step);
  }
};

#define DEFINE_ROWS(ROWS, NAME, T)                                                                \
  NN_KERNEL nn_grouped_linear_tensor_core_##ROWS##_##NAME(                                        \
      const T *x, const T *weight, const int3 *parts, const int *order, T *out, GroupedShape s) { \
    grouped_linear<ROWS>(x, Dense<T>{weight}, parts, order, out, s);                                   \
  }
#define DEFINE(NAME, T) DEFINE_ROWS(32, NAME, T) DEFINE_ROWS(64, NAME, T)
DEFINE(f16, half_t)
DEFINE(bf16, bf16_t)
