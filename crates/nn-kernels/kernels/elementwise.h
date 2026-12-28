#include "gpu.h"

struct Mul {
  NN_FN float operator()(float a, float b) const { return a * b; }
};
struct Swiglu {
  NN_FN float operator()(float a, float b) const { return a / (1.0f + expf(-a)) * b; }
};

template <typename F, typename T>
NN_FN void binary(const T *a, const T *b, T *out, int64 count, const Strided &s) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    int64 at_a, at_b;
    locate(s, i, at_a, at_b);
    out[i] = from_float<T>(F()(to_float(a[at_a]), to_float(b[at_b])));
  }
}

#define DEFINE(NAME, T)                                                               \
  NN_KERNEL nn_add_##NAME(const T *a, const T *b, T *out, int64 count, Strided s) {    \
    binary<Add>(a, b, out, count, s);                                                 \
  }                                                                                   \
  NN_KERNEL nn_mul_##NAME(const T *a, const T *b, T *out, int64 count, Strided s) {    \
    binary<Mul>(a, b, out, count, s);                                                 \
  }                                                                                   \
  NN_KERNEL nn_swiglu_##NAME(const T *a, const T *b, T *out, int64 count, Strided s) { \
    binary<Swiglu>(a, b, out, count, s);                                              \
  }                                                                                   \
  NN_KERNEL nn_silu_##NAME(const T *x, T *out, int64 count) {                          \
    for (int64 i = first_item(); i < count; i += item_step()) {                        \
      const float v = to_float(x[i]);                                                 \
      out[i] = from_float<T>(v / (1.0f + expf(-v)));                                  \
    }                                                                                 \
  }
NN_FOR_FLOATS(DEFINE)
