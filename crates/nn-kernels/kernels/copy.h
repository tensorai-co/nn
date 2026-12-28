#include "gpu.h"

// The same numbers as `dtype_code` in the backend.
enum { F32, F16, BF16, I32, BOOL };

NN_FN float load(const void *x, int64 at, int dtype) {
  switch (dtype) {
    case F32: return ((const float *)x)[at];
    case F16: return to_float(((const half_t *)x)[at]);
    case BF16: return to_float(((const bf16_t *)x)[at]);
    case I32: return (float)((const int *)x)[at];
    default: return ((const unsigned char *)x)[at] ? 1.0f : 0.0f;
  }
}

NN_FN void store(void *out, int64 at, int dtype, float value) {
  switch (dtype) {
    case F32: ((float *)out)[at] = value; break;
    case F16: ((half_t *)out)[at] = from_float<half_t>(value); break;
    case BF16: ((bf16_t *)out)[at] = from_float<bf16_t>(value); break;
    case I32: ((int *)out)[at] = (int)value; break;
    default: ((unsigned char *)out)[at] = value != 0.0f;
  }
}

NN_KERNEL nn_convert(const void *x, void *out, int64 count, Strided s, int from, int to) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    int64 at_x, at_out;
    locate(s, i, at_x, at_out);
    store(out, at_out, to, load(x, at_x, from));
  }
}

#define DEFINE(SIZE, T)                                                         \
  NN_KERNEL nn_copy_##SIZE(const T *x, T *out, int64 count, Strided s) {         \
    for (int64 i = first_item(); i < count; i += item_step()) {                  \
      int64 at_x, at_out;                                                        \
      locate(s, i, at_x, at_out);                                               \
      out[at_out] = x[at_x];                                                    \
    }                                                                           \
  }
DEFINE(1, unsigned char)
DEFINE(2, unsigned short)
DEFINE(4, unsigned)
