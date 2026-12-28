// nn-build: min-target sm_80
#include "grouped_tensor_core.h"

template <typename T>
struct Dense {
  static const int STAGE = COLUMNS * DEPTH * sizeof(T), SPARE = 0;
  const T *weight, *matrix;
  int first, rows, dim;

  NN_FN void pick(const GroupedShape &s, int group, int n) {
    matrix = weight + (int64)group * s.rows * s.dim;
    first = n;
    rows = s.rows;
    dim = s.dim;
  }
  NN_FN void start(unsigned char *stage, int depth) {
    start_tile<COLUMNS, DEPTH>((TileRow<T> *)stage, matrix, first, rows, depth, dim);
  }
  NN_FN TileRow<T> *ready(unsigned char *stage, unsigned char *, int) {
    return (TileRow<T> *)stage;
  }
};

#define DEFINE(NAME, T)                                                                           \
  NN_KERNEL nn_grouped_linear_tensor_core_##NAME(const T *x, const T *weight, const int *groups,  \
                                                 const int *order, T *out, GroupedShape s) {      \
    grouped_linear(x, Dense<T>{weight}, groups, order, out, s);                                   \
  }
DEFINE(f16, half_t)
DEFINE(bf16, bf16_t)
