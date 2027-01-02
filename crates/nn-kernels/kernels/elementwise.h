#include "gpu.h"

// The same numbers as `unary_code` in the backend.
enum { SILU, SIGMOID, RELU, TANH, EXP, SOFTPLUS, GELU, GELU_TANH, CLAMP, AFFINE, XIELU, SQRT };

// `p` and `q` are the settings of the operations that have some.
NN_FN float unary(int operation, float x, float p, float q) {
  switch (operation) {
    case SILU: return x / (1.0f + expf(-x));
    case SIGMOID: return 1.0f / (1.0f + expf(-x));
    // Unlike `fmaxf`, these comparisons keep NaN.
    case RELU: return x < 0.0f ? 0.0f : x;
    case TANH: return tanhf(x);
    case EXP: return expf(x);
    case SOFTPLUS: return log1pf(expf(-fabsf(x))) + (x > 0.0f ? x : 0.0f);
    case GELU: return 0.5f * x * erfcf(x * -0.70710678f);
    case GELU_TANH: return 0.5f * x * (1.0f + tanhf((x + 0.044715f * x * x * x) * 0.79788456f));
    case CLAMP: return x < p ? p : x > q ? q : x;
    case XIELU: return (x > 0.0f ? p * x * x : q * (expm1f(x) - x)) + 0.5f * x;
    case SQRT: return sqrtf(x);
    default: return x * p + q;
  }
}

struct Sub {
  NN_FN float operator()(float a, float b) const { return a - b; }
};
struct Mul {
  NN_FN float operator()(float a, float b) const { return a * b; }
};
struct Div {
  NN_FN float operator()(float a, float b) const { return a / b; }
};
struct Glu {
  NN_FN float operator()(float a, float b) const { return a / (1.0f + expf(-b)); }
};
struct Swiglu {
  float alpha, beta, limit;
  NN_FN float operator()(float a, float b) const {
    // These comparisons keep NaN.
    a = a > limit ? limit : a;
    b = b > limit ? limit : b < -limit ? -limit : b;
    return a / (1.0f + expf(-alpha * a)) * (b + beta);
  }
};

template <typename F, typename T>
NN_FN void binary(const T *a, const T *b, T *out, int64 count, const Strided &s, F f = F()) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    int64 at_a, at_b;
    locate(s, i, at_a, at_b);
    out[i] = from_float<T>(f(to_float(a[at_a]), to_float(b[at_b])));
  }
}

// Here `count` and `s` count groups of 8 neighbors.
template <typename F, typename T>
NN_FN void binary_eight(const T *a, const T *b, T *out, int64 count, const Strided &s, F f = F()) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    int64 at_a, at_b;
    locate(s, i, at_a, at_b);
    float x[8], y[8];
    read_eight(a + at_a * 8, x);
    read_eight(b + at_b * 8, y);
#pragma unroll
    for (int k = 0; k < 8; k++) x[k] = f(x[k], y[k]);
    write_eight(out + i * 8, x);
  }
}

#define DEFINE_BINARY(OPERATION, F, NAME, T)                                          \
  NN_KERNEL nn_##OPERATION##_##NAME(const T *a, const T *b, T *out, int64 count,       \
                                    Strided s) {                                      \
    binary<F>(a, b, out, count, s);                                                   \
  }                                                                                   \
  NN_KERNEL nn_##OPERATION##_eight_##NAME(const T *a, const T *b, T *out, int64 count, \
                                          Strided s) {                                \
    binary_eight<F>(a, b, out, count, s);                                             \
  }
#define DEFINE(NAME, T)                                                               \
  DEFINE_BINARY(add, Add, NAME, T)                                                    \
  DEFINE_BINARY(sub, Sub, NAME, T)                                                    \
  DEFINE_BINARY(mul, Mul, NAME, T)                                                    \
  DEFINE_BINARY(div, Div, NAME, T)                                                    \
  DEFINE_BINARY(glu, Glu, NAME, T)                                                    \
  NN_KERNEL nn_swiglu_##NAME(const T *a, const T *b, T *out, int64 count, Strided s,   \
                             Swiglu f) {                                              \
    binary(a, b, out, count, s, f);                                                   \
  }                                                                                   \
  NN_KERNEL nn_swiglu_eight_##NAME(const T *a, const T *b, T *out, int64 count,        \
                                   Strided s, Swiglu f) {                             \
    binary_eight(a, b, out, count, s, f);                                             \
  }                                                                                   \
  NN_KERNEL nn_unary_##NAME(const T *x, T *out, int64 count, int operation, float p,   \
                            float q) {                                                \
    for (int64 i = first_item(); i < count; i += item_step())                          \
      out[i] = from_float<T>(unary(operation, to_float(x[i]), p, q));                 \
  }                                                                                   \
  NN_KERNEL nn_unary_eight_##NAME(const T *x, T *out, int64 count, int operation,      \
                                  float p, float q) {                                 \
    for (int64 i = first_item(); i < count; i += item_step()) {                        \
      float v[8];                                                                     \
      read_eight(x + i * 8, v);                                                       \
      _Pragma("unroll") for (int k = 0; k < 8; k++) v[k] = unary(operation, v[k], p, q); \
      write_eight(out + i * 8, v);                                                    \
    }                                                                                 \
  }                                                                                   \
  NN_KERNEL nn_masked_fill_##NAME(const T *x, const unsigned char *mask, T *out,       \
                                  int64 count, Strided s, float value) {               \
    for (int64 i = first_item(); i < count; i += item_step()) {                        \
      int64 at_x, at_mask;                                                            \
      locate(s, i, at_x, at_mask);                                                    \
      out[i] = mask[at_mask] ? from_float<T>(value) : x[at_x];                        \
    }                                                                                 \
  }
NN_FOR_FLOATS(DEFINE)
