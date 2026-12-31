#include "gpu.h"

// An index outside the table gives NaN, because a GPU cannot report an error.

template <typename T>
NN_FN void pick_row(const int *ids, const T *weight, T *out, int rows, int dim, T missing) {
  const int id = ids[blockIdx.x];
  const bool valid = id >= 0 && id < rows;
  const T *row = weight + (valid ? (int64)id * dim : 0);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    out[(int64)blockIdx.x * dim + i] = valid ? row[i] : missing;
}
// For quantized tables. These bits are NaN in FP8.
NN_KERNEL nn_embedding_bytes(const int *ids, const unsigned char *weight, unsigned char *out,
                             int rows, int dim) {
  pick_row<unsigned char>(ids, weight, out, rows, dim, 255);
}

#define DEFINE(NAME, T)                                                                     \
  NN_KERNEL nn_embedding_##NAME(const int *ids, const T *weight, T *out, int rows, int dim) { \
    pick_row<T>(ids, weight, out, rows, dim, from_float<T>(NAN));                           \
  }                                                                                         \
  NN_KERNEL nn_gather_##NAME(const T *x, const int *indices, T *out, int64 count, int size,  \
                             int picks) {                                                   \
    for (int64 i = first_item(); i < count; i += item_step()) {                              \
      const int at = indices[i];                                                            \
      const bool valid = at >= 0 && at < size;                                              \
      out[i] = valid ? x[i / picks * size + at] : from_float<T>(NAN);                       \
    }                                                                                       \
  }
NN_FOR_FLOATS(DEFINE)
