// The few things that differ between CUDA and HIP, and helpers for both.
#pragma once

#if defined(__HIP__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#endif

// `long` has another size on Windows.
typedef long long int64;

#define NN_KERNEL extern "C" __global__ void
#define NN_FN __device__ __forceinline__

// Defines one kernel for each float type. The macro gets a suffix and a type.
#define NN_FOR_FLOATS(MACRO) \
  MACRO(f32, float)          \
  MACRO(f16, half_t)         \
  MACRO(bf16, bf16_t)

typedef __half half_t;

// The upper half of a 32-bit float.
struct bf16_t {
  unsigned short bits;
};

NN_FN float to_float(float x) { return x; }
NN_FN float to_float(half_t x) { return __half2float(x); }
NN_FN float to_float(bf16_t x) { return __uint_as_float((unsigned)x.bits << 16); }

// Rounds to the nearest value, and to the even one if two are as near.
template <typename T>
NN_FN T from_float(float x);
template <>
NN_FN float from_float<float>(float x) {
  return x;
}
template <>
NN_FN half_t from_float<half_t>(float x) {
  return __float2half(x);
}
template <>
NN_FN bf16_t from_float<bf16_t>(float x) {
  const unsigned bits = __float_as_uint(x);
  const unsigned rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
  return {(unsigned short)(isnan(x) ? 0x7fc0 : rounded)};
}

struct Add {
  NN_FN float operator()(float a, float b) const { return a + b; }
};
struct Max {
  NN_FN float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Combines one value per thread. All threads of the block must call this, and
// the block size must be a power of two. The order is fixed, so results repeat
// exactly.
template <typename F>
NN_FN float combine(float *shared, float value, F f) {
  shared[threadIdx.x] = value;
  for (int step = blockDim.x / 2; step > 0; step /= 2) {
    __syncthreads();
    if (threadIdx.x < step) shared[threadIdx.x] = f(shared[threadIdx.x], shared[threadIdx.x + step]);
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

// Work that does not depend on its neighbors is spread over all threads.
NN_FN int64 first_item() { return (int64)blockIdx.x * blockDim.x + threadIdx.x; }
NN_FN int64 item_step() { return (int64)gridDim.x * blockDim.x; }

#define NN_MAX_DIMS 6

// Two inputs or an input and an output with any strides.
struct Strided {
  int64 shape[NN_MAX_DIMS];
  int64 a[NN_MAX_DIMS];
  int64 b[NN_MAX_DIMS];
};

NN_FN void locate(const Strided &s, int64 item, int64 &a, int64 &b) {
  a = 0;
  b = 0;
  for (int i = NN_MAX_DIMS - 1; i >= 0; i--) {
    const int64 at = item % s.shape[i];
    item /= s.shape[i];
    a += at * s.a[i];
    b += at * s.b[i];
  }
}
