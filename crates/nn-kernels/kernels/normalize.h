#include "gpu.h"
#include "types.h"

// One block for each row.

// `rows` says where each row of x starts. `weight` and `bias` may be missing.
// With `center`, the mean is subtracted first.
template <typename T, typename W>
NN_FN void normalize(const T *x, const W *weight, const W *bias, T *out, int dim, float eps,
                     bool center, const Strided &rows) {
  __shared__ float shared[256];
  int64 start, unused;
  locate(rows, blockIdx.x, start, unused);
  x += start;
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

template <typename T, typename W>
NN_FN void normalize_eight(const T *x, const W *weight, const W *bias, T *out, int dim, float eps,
                           bool center, const Strided &rows) {
  __shared__ float shared[256];
  int64 start, unused;
  locate(rows, blockIdx.x, start, unused);
  x += start;
  out += (int64)blockIdx.x * dim;
  float v[8], mean = 0.0f;
  if (center) {
    float sum = 0.0f;
    for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
      read_eight(x + i, v);
#pragma unroll
      for (int k = 0; k < 8; k++) sum += v[k];
    }
    mean = combine(shared, sum, Add()) / dim;
  }
  float sum = 0.0f;
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(x + i, v);
#pragma unroll
    for (int k = 0; k < 8; k++) sum += (v[k] - mean) * (v[k] - mean);
  }
  const float scale = 1.0f / sqrtf(combine(shared, sum, Add()) / dim + eps);
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    float w[8];
    read_eight(x + i, v);
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = (v[k] - mean) * scale;
    if (weight) {
      read_eight(weight + i, w);
#pragma unroll
      for (int k = 0; k < 8; k++) v[k] *= w[k];
    }
    if (bias) {
      read_eight(bias + i, w);
#pragma unroll
      for (int k = 0; k < 8; k++) v[k] += w[k];
    }
    write_eight(out + i, v);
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

template <typename T>
NN_FN void softmax_eight(const T *x, T *out, int dim) {
  __shared__ float shared[256];
  x += (int64)blockIdx.x * dim;
  out += (int64)blockIdx.x * dim;
  float v[8], max = -INFINITY, sum = 0.0f;
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(x + i, v);
#pragma unroll
    for (int k = 0; k < 8; k++) max = fmaxf(max, v[k]);
  }
  max = combine(shared, max, Max());
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(x + i, v);
#pragma unroll
    for (int k = 0; k < 8; k++) sum += expf(v[k] - max);
  }
  sum = combine(shared, sum, Add());
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(x + i, v);
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = expf(v[k] - max) / sum;
    write_eight(out + i, v);
  }
}

// Rounds to whole steps of 1/127 of the largest value.
template <typename T>
NN_FN void round_rows(const T *x, T *out, int dim) {
  __shared__ float shared[256];
  x += (int64)blockIdx.x * dim;
  out += (int64)blockIdx.x * dim;
  float largest = 1e-5f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) largest = fmaxf(largest, fabsf(to_float(x[i])));
  const float scale = 127.0f / combine(shared, largest, Max());
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    out[i] = from_float<T>(rintf(to_float(x[i]) * scale) / scale);
}

// Rounds each 16 values to 4-bit floats, which share one scale as an 8-bit float. `count` is the
// number of these groups.
template <typename T>
NN_FN void round_nvfp4(const T *x, T *out, int64 count) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    float v[16], largest = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      v[k] = to_float(x[i * 16 + k]);
      largest = fmaxf(largest, fabsf(v[k]));
    }
    const float scale = from_e4m3(to_e4m3(fminf(fmaxf(largest / 6.0f, 1.0f / 512), 448.0f)));
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const float size = fminf(fabsf(v[k] / scale), 6.0f);
      const float step = size < 2.0f ? 0.5f : size < 4.0f ? 1.0f : 2.0f;
      out[i * 16 + k] = from_float<T>(copysignf(rintf(size / step) * step, v[k]) * scale);
    }
  }
}

#define DEFINE_NORM(X, TX, W, TW)                                                             \
  NN_KERNEL nn_normalize_##X##_##W(const TX *x, const TW *weight, const TW *bias, TX *out,    \
                                   int dim, float eps, int center, Strided rows) {                         \
    normalize(x, weight, bias, out, dim, eps, center, rows);                                       \
  }                                                                                          \
  NN_KERNEL nn_normalize_eight_##X##_##W(const TX *x, const TW *weight, const TW *bias,       \
                                         TX *out, int dim, float eps, int center, Strided rows) {          \
    normalize_eight(x, weight, bias, out, dim, eps, center, rows);                                 \
  }
#define DEFINE(NAME, T)                                                                \
  DEFINE_NORM(NAME, T, f32, float)                                                     \
  DEFINE_NORM(NAME, T, f16, half_t)                                                    \
  DEFINE_NORM(NAME, T, bf16, bf16_t)                                                   \
  NN_KERNEL nn_round_rows_##NAME(const T *x, T *out, int dim) { round_rows(x, out, dim); } \
  NN_KERNEL nn_round_nvfp4_##NAME(const T *x, T *out, int64 count) {                   \
    round_nvfp4(x, out, count);                                                        \
  }                                                                                    \
  NN_KERNEL nn_softmax_##NAME(const T *x, T *out, int dim) { softmax(x, out, dim); } \
  NN_KERNEL nn_softmax_eight_##NAME(const T *x, T *out, int dim) { softmax_eight(x, out, dim); }
NN_FOR_FLOATS(DEFINE)
