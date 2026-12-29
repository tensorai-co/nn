#include "gpu.h"

#include "types.h"

NN_FN double load(const void *x, int64 at, int dtype) {
  switch (dtype) {
    case I32: return ((const int *)x)[at];
    case BOOL: return ((const unsigned char *)x)[at] != 0;
    case U8: return ((const unsigned char *)x)[at];
    case I8: return ((const signed char *)x)[at];
    case I64: return ((const int64 *)x)[at];
    default: return load_float(x, at, dtype);
  }
}

NN_FN void store_float(void *out, int64 at, int dtype, float value) {
  switch (dtype) {
    case F32: ((float *)out)[at] = value; break;
    case F16: ((half_t *)out)[at] = from_float<half_t>(value); break;
    case BF16: ((bf16_t *)out)[at] = from_float<bf16_t>(value); break;
    default: ((unsigned char *)out)[at] = to_e4m3(value);
  }
}

// Values that do not fit an integer become the nearest one.
NN_FN void store(void *out, int64 at, int dtype, double value) {
  switch (dtype) {
    case I32: ((int *)out)[at] = (int)fmin(fmax(value, -2147483648.0), 2147483647.0); break;
    case BOOL: ((unsigned char *)out)[at] = value != 0.0; break;
    case U8: ((unsigned char *)out)[at] = (int)fmin(fmax(value, 0.0), 255.0); break;
    case I8: ((signed char *)out)[at] = (int)fmin(fmax(value, -128.0), 127.0); break;
    case I64: ((int64 *)out)[at] = (int64)value; break;
    default: store_float(out, at, dtype, (float)value);
  }
}

NN_KERNEL nn_convert(const void *x, void *out, int64 count, Strided s, int from, int to) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    int64 at_x, at_out;
    locate(s, i, at_x, at_out);
    // Many GPUs are slow with `double`.
    if (is_float(from) && is_float(to))
      store_float(out, at_out, to, load_float(x, at_x, from));
    else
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
  }                                                                             \
  /* `s` has all dimensions but the one that `indices` is for. */               \
  NN_KERNEL nn_index_copy_##SIZE(const T *x, const int *indices, T *out, int64 count, \
                                 Strided s, int picks, int64 step_x, int64 step_out, \
                                 int size) {                                    \
    for (int64 i = first_item(); i < count; i += item_step()) {                  \
      int64 at_x, at_out;                                                        \
      locate(s, i % (count / picks), at_x, at_out);                             \
      const int64 pick = i / (count / picks);                                    \
      const int to = indices[pick];                                             \
      if (to >= 0 && to < size) out[at_out + to * step_out] = x[at_x + pick * step_x]; \
    }                                                                           \
  }
DEFINE(1, unsigned char)
DEFINE(2, unsigned short)
DEFINE(4, unsigned)
DEFINE(8, unsigned long long)
// For several neighbors at once
DEFINE(16, uint4)
