#pragma once
#include "gpu.h"

// The same numbers as `dtype_code` in the backend.
enum { F32, F16, BF16, I32, BOOL, U8, I8, I64, F8E4M3 };

NN_FN bool is_float(int dtype) { return dtype <= BF16 || dtype == F8E4M3; }

// An 8-bit float with 4 exponent bits and 3 more for the value.
NN_FN float from_e4m3(unsigned code) {
  const unsigned size = code & 0x7f, sign = (code & 0x80) << 24;
  if (size == 0x7f) return NAN;
  // Below 8 the exponent is 0, and the values are 1/512 apart.
  const float value = size < 8 ? size * (1.0f / 512) : __uint_as_float((size << 20) + (120u << 23));
  return __uint_as_float(__float_as_uint(value) | sign);
}

NN_FN unsigned char to_e4m3(float x) {
  const unsigned bits = __float_as_uint(x), size = bits & 0x7fffffff, sign = bits >> 31 << 7;
  if (isnan(x)) return sign | 0x7f;
  if (fabsf(x) < 1.0f / 64) return sign | (unsigned)rintf(fabsf(x) * 512);
  const unsigned rounded = (size + 0x7ffff + (size >> 20 & 1)) >> 20;
  return sign | min(rounded - (120u << 3), 0x7fu);
}

NN_FN float load_float(const void *x, int64 at, int dtype) {
  switch (dtype) {
    case F32: return ((const float *)x)[at];
    case F16: return to_float(((const half_t *)x)[at]);
    case BF16: return to_float(((const bf16_t *)x)[at]);
    default: return from_e4m3(((const unsigned char *)x)[at]);
  }
}
