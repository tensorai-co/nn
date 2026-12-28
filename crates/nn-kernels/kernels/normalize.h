#include "gpu.h"

// One block for each row.

// `weight` and `bias` may be missing. With `center`, the mean is subtracted
// first.
template <typename T, typename W>
NN_FN void normalize(const T *x, const W *weight, const W *bias, T *out, int dim, float eps,
                     bool center) {
  __shared__ float shared[256];
  x += (int64)blockIdx.x * dim;
  out += (int64)blockIdx.x * dim;
  float mean = 0.0f;
  if (center) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += to_float(x[i]);
    mean = combine(shared, sum, Add()) / dim;
  }
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = to_float(x[i]) - mean;
    sum += v * v;
  }
  const float scale = 1.0f / sqrtf(combine(shared, sum, Add()) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (to_float(x[i]) - mean) * scale;
    if (weight) v *= to_float(weight[i]);
    if (bias) v += to_float(bias[i]);
    out[i] = from_float<T>(v);
  }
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

#define DEFINE_NORM(X, TX, W, TW)                                                             \
  NN_KERNEL nn_normalize_##X##_##W(const TX *x, const TW *weight, const TW *bias, TX *out,    \
                                   int dim, float eps, int center) {                         \
    normalize(x, weight, bias, out, dim, eps, center);                                       \
  }
#define DEFINE(NAME, T)                                                                \
  DEFINE_NORM(NAME, T, f32, float)                                                     \
  DEFINE_NORM(NAME, T, f16, half_t)                                                    \
  DEFINE_NORM(NAME, T, bf16, bf16_t)                                                   \
  NN_KERNEL nn_softmax_##NAME(const T *x, T *out, int dim) { softmax(x, out, dim); }
NN_FOR_FLOATS(DEFINE)
