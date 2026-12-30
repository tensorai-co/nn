#include "quantized.h"

// Each row of x is multiplied by a quantized matrix. With `groups`, each row
// has its own, or `each` ones. `bias` has a row for each matrix, or is null. Each block
// computes 8 values for one row, and 32 threads share the work of each.
#define VALUES 8
#define THREADS 32

template <int FORMAT, typename T>
NN_FN void quantized_linear(const T *x, const Codes &weight, const int *groups, T *out, int count,
                            const T *bias, int each) {
  __shared__ float shared[VALUES * THREADS];
  const int group = groups ? groups[blockIdx.x] : 0, lane = threadIdx.x % THREADS;
  const int row = blockIdx.y * VALUES + threadIdx.x / THREADS, dim = weight.dim;
  const bool valid = group >= 0 && group < count;
  float sum = 0.0f;
  if (valid && row < weight.rows) {
    const T *left = x + (int64)(blockIdx.x / each) * dim;
    const unsigned char *right =
        weight.codes + ((int64)group * weight.rows + row) * (dim * Code<FORMAT>::BITS / 8);
    const bool aligned = dim % 8 == 0 && ((size_t)weight.codes | (size_t)x) % 16 == 0;
    const int64 scales = weight.scale_row(group, row);
    int64 last = -1;
    float scale = 0.0f, zero = 0.0f;
    for (int start = lane * 8; start < dim; start += THREADS * 8) {
      int64 at = scales + start / weight.block_columns;
      if (weight.order != ORDER_ROWS) {
        const int byte = start * Code<FORMAT>::BITS / 8;
        if (weight.order >= ORDER_SCALES) at = weight.scale_at(group, row, start / weight.block_columns);
        right = weight.codes + weight.code_at<Code<FORMAT>::BITS>(group, row, byte) - byte;
      }
      if (at != last) {
        scale = weight.scale(at);
        zero = weight.zero(at);
        last = at;
      }
      float added = 0.0f, zeros = 0.0f;
      if (aligned) {
        float a[8], b[8];
        read_eight(left + start, a);
        Code<FORMAT>::eight(right, start, b);
        #pragma unroll
        for (int k = 0; k < 8; k++) added += a[k] * b[k];
        if (weight.zeros)
          #pragma unroll
          for (int k = 0; k < 8; k++) zeros += a[k];
      } else {
        for (int k = start; k < min(start + 8, dim); k++) {
          added += to_float(left[k]) * Code<FORMAT>::one(right, k);
          zeros += to_float(left[k]);
        }
      }
      sum += (added - zero * zeros) * scale;
    }
  }
  shared[threadIdx.x] = sum;
  for (int step = THREADS / 2; step > 0; step /= 2) {
    __syncthreads();
    if (lane < step) shared[threadIdx.x] += shared[threadIdx.x + step];
  }
  if (lane != 0 || row >= weight.rows) return;
  float value = valid ? shared[threadIdx.x] : NAN;
  if (valid && bias) value += to_float(bias[(int64)group * weight.rows + row]);
  out[(int64)blockIdx.x * weight.rows + row] = from_float<T>(value);
}

// One thread for each 8 neighbors. `parts` counts them over all rows.
template <int FORMAT, typename T>
NN_FN void dequantize(const Codes &weight, T *out, int64 parts) {
  const int dim = weight.dim, row_parts = (dim + 7) / 8;
  const bool aligned = dim % 8 == 0 && (size_t)weight.codes % 8 == 0;
  for (int64 i = first_item(); i < parts; i += item_step()) {
    const int64 row = i / row_parts;
    const int start = i % row_parts * 8;
    int64 at = weight.scale_row(row / weight.rows, row % weight.rows) + start / weight.block_columns;
    const unsigned char *codes = weight.codes + row * (dim * Code<FORMAT>::BITS / 8);
    if (weight.order != ORDER_ROWS) {
      const int byte = start * Code<FORMAT>::BITS / 8;
      const int64 matrix = row / weight.rows;
      if (weight.order >= ORDER_SCALES)
        at = weight.scale_at(matrix, row % weight.rows, start / weight.block_columns);
      codes = weight.codes + weight.code_at<Code<FORMAT>::BITS>(matrix, row % weight.rows, byte) - byte;
    }
    const float scale = weight.scale(at), zero = weight.zero(at);
    T *to = out + row * dim + start;
    if (aligned) {
      float values[8];
      Code<FORMAT>::eight(codes, start, values);
      Eight<T> result;
      #pragma unroll
      for (int k = 0; k < 8; k++) result.set(k, from_float<T>((values[k] - zero) * scale));
      result.write(to);
    } else {
      for (int k = 0; k < min(8, dim - start); k++)
        to[k] = from_float<T>((Code<FORMAT>::one(codes, start + k) - zero) * scale);
    }
  }
}

// Stores codes and scales in the order of a prepared weight, 16 bytes and one scale at
// a time. `weight` has the new order, but its codes and scales are still in the usual one.
template <int BITS>
NN_FN void prepare_codes(const Codes &weight, uint4 *out, int64 parts) {
  const int row_parts = weight.dim * BITS / 128;
  for (int64 i = first_item(); i < parts; i += item_step()) {
    const int64 row = i / row_parts;
    const int at = i % row_parts * 16;
    out[weight.code_at<BITS>(row / weight.rows, row % weight.rows, at) / 16] =
        ((const uint4 *)weight.codes)[i];
  }
}
NN_KERNEL nn_prepare_codes_4(Codes weight, uint4 *out, int64 parts) {
  prepare_codes<4>(weight, out, parts);
}
NN_KERNEL nn_prepare_codes_8(Codes weight, uint4 *out, int64 parts) {
  prepare_codes<8>(weight, out, parts);
}
// Also sets `others` to 1 if a scale is not a power of two, or if a 4-bit float times this
// scale may not be a normal number in BF16.
NN_KERNEL nn_prepare_scales(Codes weight, unsigned short *out, int *others, int64 count) {
  const int columns = weight.dim / weight.block_columns;
  for (int64 i = first_item(); i < count; i += item_step()) {
    const int64 row = i / columns;
    const unsigned scale = ((const unsigned short *)weight.scales)[i];
    out[weight.scale_at(row / weight.rows, row % weight.rows, i % columns)] = scale;
    if (scale & 0x807f || scale - 0x100 >= 0x7c00) *others = 1;
  }
}

#define DEFINE_FORMAT(FORMAT_NAME, FORMAT, NAME, T)                                             \
  NN_KERNEL nn_quantized_linear_##FORMAT_NAME##_##NAME(const T *x, Codes weight,                \
                                                       const int *groups, T *out, int count,    \
                                                       const T *bias, int each) {               \
    quantized_linear<FORMAT>(x, weight, groups, out, count, bias, each);                        \
  }                                                                                             \
  NN_KERNEL nn_dequantize_##FORMAT_NAME##_##NAME(Codes weight, T *out, int64 count) {           \
    dequantize<FORMAT>(weight, out, count);                                                     \
  }
#define DEFINE(NAME, T) NN_FOR_FORMATS(DEFINE_FORMAT, NAME, T)
NN_FOR_FLOATS(DEFINE)
