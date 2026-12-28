#include "gpu.h"

// Each row of x is multiplied by the matrix that `groups` picks for it. Without
// `groups` there is only one matrix. Each block computes 8 values for one row,
// and 32 threads share the work of each.
#define VALUES 8
#define THREADS 32

// Adds the products of 8 neighbors, or of fewer at the end of a row.
template <typename T>
NN_FN float dot(const T *a, const T *b, int size, bool aligned) {
  float sum = 0.0f;
  if (aligned) {
    float left[8], right[8];
    read_eight(a, left);
    read_eight(b, right);
    #pragma unroll
    for (int k = 0; k < 8; k++) sum += left[k] * right[k];
    return sum;
  }
  for (int k = 0; k < size; k++) sum += to_float(a[k]) * to_float(b[k]);
  return sum;
}

template <typename T>
NN_FN void grouped_linear(const T *x, const T *weight, const int *groups, T *out, int count,
                          int rows, int dim) {
  __shared__ float shared[VALUES * THREADS];
  const int group = groups ? groups[blockIdx.x] : 0, lane = threadIdx.x % THREADS;
  const int row = blockIdx.y * VALUES + threadIdx.x / THREADS;
  const bool valid = group >= 0 && group < count;
  float sum = 0.0f;
  if (valid && row < rows) {
    const T *left = x + (int64)blockIdx.x * dim, *right = weight + ((int64)group * rows + row) * dim;
    const bool aligned = dim % 8 == 0 && ((size_t)x | (size_t)weight) % 16 == 0;
    for (int at = lane * 8; at < dim; at += THREADS * 8)
      sum += dot(left + at, right + at, min(8, dim - at), aligned);
  }
  shared[threadIdx.x] = sum;
  for (int step = THREADS / 2; step > 0; step /= 2) {
    __syncthreads();
    if (lane < step) shared[threadIdx.x] += shared[threadIdx.x + step];
  }
  if (lane == 0 && row < rows)
    out[(int64)blockIdx.x * rows + row] = from_float<T>(valid ? shared[threadIdx.x] : NAN);
}

#define DEFINE(NAME, T)                                                                      \
  NN_KERNEL nn_grouped_linear_##NAME(const T *x, const T *weight, const int *groups, T *out, \
                                     int count, int rows, int dim) {                         \
    grouped_linear(x, weight, groups, out, count, rows, dim);                                \
  }
NN_FOR_FLOATS(DEFINE)
