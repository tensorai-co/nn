// Instructions of Ampere and later for fast matrix products.
//
// `multiply_add` adds a 16 x 8 result from 16 rows and 8 columns that are 16
// values deep. All 32 threads of a warp take part, and each holds a piece of
// every matrix. With r = lane / 4 and c = 2 * (lane % 4), the pieces are:
//   left   (16 rows x 16 deep)    (r, c) (r + 8, c) (r, c + 8) (r + 8, c + 8)
//   right  (8 columns x 16 deep)  (r, c) (r, c + 8)
//   result (16 rows x 8 columns)  (r, c) (r, c + 1) (r + 8, c) (r + 8, c + 1)
// Each register of an input holds two neighbors in depth.
//
// `load_four` reads four 8 x 8 matrices from shared memory into such pieces.
#pragma once
#include <gpu.h>

#define NN_MATRIX_INSTRUCTION(TYPE)                                                       \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE                     \
               ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"               \
               : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])                   \
               : "r"(left[0]), "r"(left[1]), "r"(left[2]), "r"(left[3]), "r"(right[0]),   \
                 "r"(right[1]))

template <typename T>
NN_FN void multiply_add(float *sum, const unsigned *left, const unsigned *right);
template <>
NN_FN void multiply_add<half_t>(float *sum, const unsigned *left, const unsigned *right) {
  NN_MATRIX_INSTRUCTION("f16");
}
template <>
NN_FN void multiply_add<bf16_t>(float *sum, const unsigned *left, const unsigned *right) {
  NN_MATRIX_INSTRUCTION("bf16");
}

NN_FN unsigned shared_address(const void *at) { return (unsigned)__cvta_generic_to_shared(at); }

// Each thread passes the address of one row: threads 0 to 7 those of the first
// matrix, and so on. With `TRANSPOSE`, each matrix is flipped.
template <bool TRANSPOSE>
NN_FN void load_four(unsigned *to, const void *row) {
  if (TRANSPOSE)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(to[0]), "=r"(to[1]), "=r"(to[2]), "=r"(to[3])
                 : "r"(shared_address(row)));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(to[0]), "=r"(to[1]), "=r"(to[2]), "=r"(to[3])
                 : "r"(shared_address(row)));
}

// Where to find 8 values of a tile in shared memory: those of `row` that start
// at `column`, which must be a multiple of 8.
//
// Shared memory has 32 banks, and each can serve one address at a time. The
// instructions above read 8 rows at once, and in a plain layout the same part
// of every row would often sit in the same banks. So the parts of each row are
// stored in a different order.
template <typename T, int WIDTH>
NN_FN T *part(T (*tile)[WIDTH], int row, int column) {
  // The largest power of two that divides the number of parts, up to 8.
  const int parts = WIDTH / 8, group = parts % 8 == 0 ? 8 : parts % 4 == 0 ? 4 : parts % 2 == 0 ? 2 : 1;
  return &tile[row][((column / 8) ^ (row / (8 / group) % group)) * 8];
}

// The left side: 16 rows, 16 deep.
template <typename T, int WIDTH>
NN_FN void load_left(unsigned *to, T (*tile)[WIDTH], int row, int depth) {
  const int lane = threadIdx.x % 32;
  load_four<false>(to, part(tile, row + lane % 16, depth + lane / 16 * 8));
}
// The right side for two results: 16 columns, each stored as a row.
template <typename T, int WIDTH>
NN_FN void load_right(unsigned *to, T (*tile)[WIDTH], int row, int depth) {
  const int lane = threadIdx.x % 32;
  load_four<false>(to, part(tile, row + lane % 8 + lane / 16 * 8, depth + lane / 8 % 2 * 8));
}
// The right side for two results: 16 rows deep, 16 columns.
template <typename T, int WIDTH>
NN_FN void load_right_flipped(unsigned *to, T (*tile)[WIDTH], int row, int column) {
  const int lane = threadIdx.x % 32;
  load_four<true>(to, part(tile, row + lane % 16, column + lane / 16 * 8));
}

// Starts copying 16 bytes from main to shared memory without waiting.
NN_FN void start_copy(void *to, const void *from) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(shared_address(to)), "l"(from)
               : "memory");
}
// The same for 4 bytes.
NN_FN void start_copy_4(void *to, const void *from) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
               :
               : "r"(shared_address(to)), "l"(from)
               : "memory");
}
// Ends a group of copies.
NN_FN void end_copies() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// Waits until at most `LEFT` groups are still running.
template <int LEFT>
NN_FN void wait_copies() {
  asm volatile("cp.async.wait_group %0;" ::"n"(LEFT) : "memory");
}

// Starts copying a tile. Its rows from `first` to before `last` exist, and
// row i starts `offset(i)` values into `from`. All other values become 0.
template <int ROWS, int DEPTH, typename T, typename F>
NN_FN void start_rows(T (*to)[DEPTH], const T *from, int first, int last, int start, int dim,
                      F offset) {
  const int steps = DEPTH / 8;  // 8 values are 16 bytes
  for (int i = threadIdx.x; i < ROWS * steps; i += blockDim.x) {
    const int row = i / steps, at = start + i % steps * 8;
    T *place = part(to, row, i % steps * 8);
    if (row >= first && row < last && at < dim)
      start_copy(place, &from[offset(row) + at]);
    else
      *(uint4 *)place = {0, 0, 0, 0};
  }
}

// The same for the rows of a packed matrix, from row `first` on.
template <int ROWS, int DEPTH, typename T>
NN_FN void start_tile(T (*to)[DEPTH], const T *from, int first, int rows, int start, int dim) {
  start_rows<ROWS>(to, from, 0, rows - first, start, dim,
                   [&](int i) { return (int64)(first + i) * dim; });
}

// Rounds two values and puts them in one register.
template <typename T>
NN_FN unsigned pack(float low, float high);
template <>
NN_FN unsigned pack<half_t>(float low, float high) {
  const half2 both = __floats2half2_rn(low, high);
  return __half_as_ushort(both.x) | ((unsigned)__half_as_ushort(both.y) << 16);
}
template <>
NN_FN unsigned pack<bf16_t>(float low, float high) {
  unsigned both;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(both) : "f"(high), "f"(low));
  return both;
}

// 2 to the power of x, in one instruction.
NN_FN float power_of_two(float x) {
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}
