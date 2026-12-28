#include "gpu.h"

// Turns `size` values, which are `step` apart, into one. `s.a` tells where the
// first value for each result is.

// The same numbers as in the backend.
enum { SUM, MEAN, MAX };

NN_FN float first_value(int operation) { return operation == MAX ? -INFINITY : 0.0f; }
NN_FN float join(int operation, float a, float b) { return operation == MAX ? fmaxf(a, b) : a + b; }
NN_FN float finish(int operation, float value, int size) {
  return operation == MEAN ? value / size : value;
}

// One thread for each result.
template <typename T>
NN_FN void reduce(const T *x, T *out, int64 count, const Strided &s, int size, int64 step,
                  int operation) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    int64 at, unused;
    locate(s, i, at, unused);
    float value = first_value(operation);
    for (int k = 0; k < size; k++) value = join(operation, value, to_float(x[at + k * step]));
    out[i] = from_float<T>(finish(operation, value, size));
  }
}

// One block for each result.
template <typename T>
NN_FN void reduce_large(const T *x, T *out, const Strided &s, int size, int64 step,
                        int operation) {
  __shared__ float shared[256];
  int64 at, unused;
  locate(s, blockIdx.x, at, unused);
  float value = first_value(operation);
  for (int k = threadIdx.x; k < size; k += blockDim.x)
    value = join(operation, value, to_float(x[at + k * step]));
  value = operation == MAX ? combine(shared, value, Max()) : combine(shared, value, Add());
  if (threadIdx.x == 0) out[blockIdx.x] = from_float<T>(finish(operation, value, size));
}

// One block for each 32 results, for values that are not neighbors. Reading
// those for one result at a time would be slow.
template <typename T>
NN_FN void reduce_columns(const T *x, T *out, int64 count, const Strided &s, int size, int64 step,
                          int operation) {
  __shared__ float shared[256];
  const int64 i = (int64)blockIdx.x * 32 + threadIdx.x % 32;
  float value = first_value(operation);
  if (i < count) {
    int64 at, unused;
    locate(s, i, at, unused);
    #pragma unroll 8
    for (int k = threadIdx.x / 32; k < size; k += 8)
      value = join(operation, value, to_float(x[at + k * step]));
  }
  shared[threadIdx.x] = value;
  __syncthreads();
  if (threadIdx.x >= 32 || i >= count) return;
  for (int k = 1; k < 8; k++) value = join(operation, value, shared[threadIdx.x + k * 32]);
  out[i] = from_float<T>(finish(operation, value, size));
}

#define DEFINE(NAME, T)                                                                      \
  NN_KERNEL nn_reduce_##NAME(const T *x, T *out, int64 count, Strided s, int size, int64 step, \
                             int operation) {                                                \
    reduce(x, out, count, s, size, step, operation);                                         \
  }                                                                                          \
  NN_KERNEL nn_reduce_large_##NAME(const T *x, T *out, Strided s, int size, int64 step,       \
                                   int operation) {                                          \
    reduce_large(x, out, s, size, step, operation);                                          \
  }                                                                                          \
  NN_KERNEL nn_reduce_columns_##NAME(const T *x, T *out, int64 count, Strided s, int size,    \
                                     int64 step, int operation) {                            \
    reduce_columns(x, out, count, s, size, step, operation);                                 \
  }
NN_FOR_FLOATS(DEFINE)
