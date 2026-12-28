#include "gpu.h"

// One block for each row.

template <typename T, typename W>
NN_FN void rms_norm(const T *x, const W *weight, T *out, int dim, float eps) {
  __shared__ float shared[256];
  x += (int64)blockIdx.x * dim;
  out += (int64)blockIdx.x * dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = to_float(x[i]);
    sum += v * v;
  }
  const float scale = 1.0f / sqrtf(combine(shared, sum, Add()) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    out[i] = from_float<T>(to_float(x[i]) * scale * to_float(weight[i]));
}

template <typename T>
NN_FN void softmax(const T *x, T *out, int dim) {
  __shared__ float shared[256];
  x += (int64)blockIdx.x * dim;
  out += (int64)blockIdx.x * dim;
  float max = -INFINITY;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) max = fmaxf(max, to_float(x[i]));
  max = combine(shared, max, Max());
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += expf(to_float(x[i]) - max);
  sum = combine(shared, sum, Add());
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    out[i] = from_float<T>(expf(to_float(x[i]) - max) / sum);
}

#define DEFINE_NORM(X, TX, W, TW)                                                              \
  NN_KERNEL nn_rms_norm_##X##_##W(const TX *x, const TW *weight, TX *out, int dim, float eps) { \
    rms_norm(x, weight, out, dim, eps);                                                        \
  }
#define DEFINE(NAME, T)                                                                \
  DEFINE_NORM(NAME, T, f32, float)                                                     \
  DEFINE_NORM(NAME, T, f16, half_t)                                                    \
  DEFINE_NORM(NAME, T, bf16, bf16_t)                                                   \
  NN_KERNEL nn_softmax_##NAME(const T *x, T *out, int dim) { softmax(x, out, dim); }
NN_FOR_FLOATS(DEFINE)
