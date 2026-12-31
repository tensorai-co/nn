#pragma once
#include "types.h"

// How the codes of a weight are stored; the same numbers as `format_code` in
// the backend.
enum { CODE_F8E4M3, CODE_I8, CODE_U8, CODE_I4, CODE_U4, CODE_F4E2M1 };

#define NN_FOR_FORMATS(MACRO, ...) \
  MACRO(f8e4m3, CODE_F8E4M3, __VA_ARGS__) \
  MACRO(i8, CODE_I8, __VA_ARGS__)         \
  MACRO(u8, CODE_U8, __VA_ARGS__)         \
  MACRO(i4, CODE_I4, __VA_ARGS__)         \
  MACRO(u4, CODE_U4, __VA_ARGS__)         \
  MACRO(f4e2m1, CODE_F4E2M1, __VA_ARGS__)

// The order of a weight, the same numbers as in the backend. In a prepared one, what a fast
// kernel reads together is in one place: 64 bytes from each of 128 rows, then the next 64
// bytes of the same rows. With ORDER_SCALES, it is the same for every 8 scales of a row.
// ORDER_POWERS adds that all scales are powers of two in BF16.
enum { ORDER_ROWS, ORDER_CODES, ORDER_SCALES, ORDER_POWERS };

// A quantized weight: one or more matrices. The same layout as in the backend.
struct Codes {
  const unsigned char *codes;
  const void *scales;
  const void *zeros;  // or null
  int rows, dim;                // of each matrix
  int block_rows, block_columns;
  int scale_type, zero_type;
  float multiplier;
  int order;

  // Where byte `at` of a row of codes is.
  template <int BITS>
  NN_FN int64 code_at(int64 matrix, int row, int at) const {
    return find(order >= ORDER_CODES, matrix, row, at, dim * BITS / 8, 64);
  }
  // Where scale `at` of a row is, if each row has its own ones.
  NN_FN int64 scale_at(int64 matrix, int row, int at) const {
    const int size = (dim + block_columns - 1) / block_columns;
    return find(order >= ORDER_SCALES, matrix, row, at, size, 8);
  }
  NN_FN int64 find(bool prepared, int64 matrix, int row, int at, int size, int width) const {
    const int64 start = matrix * rows * size;
    if (!prepared) return start + (int64)row * size + at;
    const int above = row / 128 * 128, left = at / width * width;
    return start + (int64)above * size + (int64)left * min(128, rows - above) +
           (row - above) * min(width, size - left) + at - left;
  }

  // Where the scales of a row start; those of its columns follow. This divides,
  // which is slow, so call it once for each row.
  NN_FN int64 scale_row(int64 matrix, int row) const {
    const int64 scale_rows = (rows + block_rows - 1) / block_rows;
    const int scale_columns = (dim + block_columns - 1) / block_columns;
    return (matrix * scale_rows + row / block_rows) * scale_columns;
  }
  NN_FN float scale(int64 at) const { return load_float(scales, at, scale_type) * multiplier; }
  // `scale` in two steps. A thread only waits for a value from memory when it
  // uses it, so it can load the bits early and go on.
  NN_FN unsigned scale_bits(int64 at) const {
    if (scale_type == F32) return ((const unsigned *)scales)[at];
    if (scale_type == F8E4M3) return ((const unsigned char *)scales)[at];
    return ((const unsigned short *)scales)[at];
  }
  NN_FN float scale_from(unsigned bits) const { return load_float(&bits, 0, scale_type) * multiplier; }
  NN_FN float zero(int64 at) const {
    if (!zeros) return 0.0f;
    if (zero_type == U8) return ((const unsigned char *)zeros)[at];
    if (zero_type == I8) return ((const signed char *)zeros)[at];
    return load_float(zeros, at, zero_type);
  }
};

template <int FORMAT>
struct Code {
  static const int BITS = FORMAT <= CODE_U8 ? 8 : 4;

  NN_FN static float value(unsigned code) {
    if (FORMAT == CODE_F8E4M3) return from_e4m3(code);
    if (FORMAT == CODE_I8) return (float)(signed char)code;
    if (FORMAT == CODE_I4) return (float)((int)(code << 28) >> 28);
    if (FORMAT == CODE_F4E2M1) {
      const unsigned size = code & 7, exponent = size >> 1;
      const float half = exponent ? (float)((2 + (size & 1)) << (exponent - 1)) : (float)(size & 1);
      return code > 7 ? half * -0.5f : half * 0.5f;
    }
    return (float)code;
  }

  // The same as `value`, but NaN in FP8 becomes 480. It builds the bits of a
  // float, because GPUs convert integers much more slowly than they add.
  NN_FN static float fast_value(unsigned code) {
    // With the bits of a small float in the place of a 32-bit one, only the
    // exponent is off, by the same amount for all values.
    if (FORMAT == CODE_F8E4M3)
      return __uint_as_float((unsigned)((int)(code << 24) >> 4) & 0x87f00000) * 0x1p120f;
    if (FORMAT == CODE_F4E2M1)
      return __uint_as_float((unsigned)((int)(code << 28) >> 6) & 0x81c00000) * 0x1p126f;
    // The last bits of 2^23 as a float count in steps of 1.
    const unsigned base = 0x4b000000, sign = FORMAT == CODE_I8 ? 128 : FORMAT == CODE_I4 ? 8 : 0;
    return __uint_as_float(base | (code ^ sign)) - (8388608.0f + sign);
  }

  // Reads 8 neighbors at once, without zero and scale. They start at a multiple
  // of 8, in a row of which the size is a multiple of 8.
  NN_FN static void eight(const unsigned char *row, int first, float (&to)[8]) {
    unsigned words[2];
    if (BITS == 8) {
      const uint2 both = *(const uint2 *)(row + first);
      words[0] = both.x;
      words[1] = both.y;
    } else {
      words[0] = *(const unsigned *)(row + first / 2);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      const unsigned word = words[k * BITS / 32];
      to[k] = fast_value(word >> (k * BITS % 32) & ((1 << BITS) - 1));
    }
  }
  NN_FN static float one(const unsigned char *row, int at) {
    return value(BITS == 8 ? row[at] : row[at / 2] >> (at % 2 * 4) & 15);
  }
};
