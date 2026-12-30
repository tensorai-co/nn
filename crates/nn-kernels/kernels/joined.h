#include "gpu.h"

// Kernels that do several small operations at once. A call takes about 3 µs even if it does
// almost nothing, so with few rows this saves more time than anything inside of them. All
// sizes and strides are multiples of 8, except in `nn_rates`.

NN_FN float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// The factor that normalizes a row, from the sum of its squares.
NN_FN float rms_scale(float *shared, float sum, int dim, float eps) {
  return 1.0f / sqrtf(combine(shared, sum, Add()) / dim + eps);
}

// sum = a + b, and out = sum, normalized. One block for each row.
template <typename T, typename W>
NN_FN void add_normalize(const T *a, const T *b, const W *weight, T *sum, T *out, int dim, float eps) {
  __shared__ float shared[256];
  const int64 row = (int64)blockIdx.x * dim;
  a += row;
  b += row;
  sum += row;
  out += row;
  float v[8], w[8], squares = 0.0f;
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(a + i, v);
    read_eight(b + i, w);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      v[k] = to_float(from_float<T>(v[k] + w[k]));
      squares += v[k] * v[k];
    }
    write_eight(sum + i, v);
  }
  const float scale = rms_scale(shared, squares, dim, eps);
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(sum + i, v);
    read_eight(weight + i, w);
    #pragma unroll
    for (int k = 0; k < 8; k++) v[k] *= scale * w[k];
    write_eight(out + i, v);
  }
}

// out = normalized x * silu(gate). `rows` says where the rows of x and of the gate start.
template <typename T, typename W>
NN_FN void gated_normalize(const T *x, const T *gate, const W *weight, T *out, int dim, float eps,
                           const Strided &rows) {
  __shared__ float shared[256];
  int64 start, gate_start;
  locate(rows, blockIdx.x, start, gate_start);
  x += start;
  gate += gate_start;
  out += (int64)blockIdx.x * dim;
  float v[8], w[8], g[8], squares = 0.0f;
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(x + i, v);
    #pragma unroll
    for (int k = 0; k < 8; k++) squares += v[k] * v[k];
  }
  const float scale = rms_scale(shared, squares, dim, eps);
  for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
    read_eight(x + i, v);
    read_eight(weight + i, w);
    read_eight(gate + i, g);
    #pragma unroll
    for (int k = 0; k < 8; k++) v[k] *= scale * w[k] * g[k] * sigmoid(g[k]);
    write_eight(out + i, v);
  }
}

// out = x + y * sigmoid(gate), with one gate for each row.
template <typename T>
NN_FN void add_gated(const T *x, const T *y, const T *gate, T *out, int64 count, int dim) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    float a[8], b[8];
    read_eight(x + i * 8, a);
    read_eight(y + i * 8, b);
    const float share = sigmoid(to_float(gate[i * 8 / dim]));
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] += b[k] * share;
    write_eight(out + i * 8, a);
  }
}

// rate = sigmoid(learn), and decay = exp(softplus(forget + bias) * scale)
template <typename T>
NN_FN void rates(const T *learn, const T *forget, const float *bias, const float *scale,
                 float *decay, float *rate, int64 count, int heads, int64 learn_step, int64 forget_step) {
  for (int64 i = first_item(); i < count; i += item_step()) {
    const int64 row = i / heads;
    const int head = i % heads;
    const float x = to_float(forget[row * forget_step + head]) + bias[head];
    rate[i] = sigmoid(to_float(learn[row * learn_step + head]));
    decay[i] = expf((fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)))) * scale[head]);
  }
}

// `HeadsShape` in `lib.rs`
struct HeadsShape {
  int64 heads_apart[3];  // for queries, keys and values
  int64 rows_apart[3];
  int64 cache;  // how many positions fit
  int heads;
  int key_heads;
  int length;
  int dim;
  int pairs;  // how many values of each half turn
  float eps[2];
};

// Queries and keys are normalized if there are weights, and turned as in `rope.h`. Queries
// go to `out`, and keys and values to their slots.
//
// Each head of a row has a team of `team` threads, which is a power of two. There are
// several teams in a block, because long prompts have very many heads.
template <typename T, typename W>
NN_FN void store_heads(const T *const (&from)[3], T *const (&to)[3], const W *const (&weights)[2],
                       const int *positions, const float *frequencies, const int *slots,
                       const HeadsShape &s, int team) {
  __shared__ float shared[256];
  const int all = s.heads + 2 * s.key_heads, lane = threadIdx.x % team;
  const int64 item = first_item() / team;
  const int row = item / all, place = item % all, others = place - s.heads;
  const int part = others < 0 ? 0 : 1 + others / s.key_heads;
  const int head = others < 0 ? place : others % s.key_heads;
  const int64 length = part == 0 ? s.length : s.cache, at = part == 0 || row >= s.length ? row : slots[row];
  const T *x = from[part] + head * s.heads_apart[part] + row * s.rows_apart[part];
  T *out = to[part] + (head * length + at) * s.dim;
  // Each thread has 8 pairs. Values after the last pair do not turn.
  const int i = lane * 8;
  const bool used = row < s.length && at >= 0 && at < length && i < s.dim / 2;
  const bool turns = part < 2 && i < s.pairs;
  const int first = i < s.pairs ? i : 2 * i, second = i < s.pairs ? i + s.pairs : 2 * i + 8;
  float a[8] = {}, b[8] = {};
  if (used) {
    read_eight(x + first, a);
    read_eight(x + second, b);
  }
  if (weights[0]) {
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) sum += a[k] * a[k] + b[k] * b[k];
    shared[threadIdx.x] = sum;
    for (int step = team / 2; step > 0; step /= 2) {
      __syncthreads();
      if (lane < step) shared[threadIdx.x] += shared[threadIdx.x + step];
    }
    __syncthreads();
    if (used && part < 2) {
      const float scale = 1.0f / sqrtf(shared[threadIdx.x - lane] / s.dim + s.eps[part]);
      float v[8], w[8];
      read_eight(weights[part] + first, v);
      read_eight(weights[part] + second, w);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        a[k] *= scale * v[k];
        b[k] *= scale * w[k];
      }
    }
  }
  if (!used) return;
  if (turns)
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      float sin, cos;
      sincosf(positions[row] * frequencies[i + k], &sin, &cos);
      const float before = a[k];
      a[k] = before * cos - b[k] * sin;
      b[k] = b[k] * cos + before * sin;
    }
  write_eight(out + first, a);
  write_eight(out + second, b);
}

#define DEFINE_WEIGHTED(X, TX, W, TW)                                                         \
  NN_KERNEL nn_add_normalize_##X##_##W(const TX *a, const TX *b, const TW *weight, TX *sum,   \
                                       TX *out, int dim, float eps) {                         \
    add_normalize(a, b, weight, sum, out, dim, eps);                                          \
  }                                                                                           \
  NN_KERNEL nn_gated_normalize_##X##_##W(const TX *x, const TX *gate, const TW *weight,       \
                                         TX *out, int dim, float eps, Strided rows) {         \
    gated_normalize(x, gate, weight, out, dim, eps, rows);                                    \
  }                                                                                           \
  NN_KERNEL nn_store_heads_##X##_##W(                                                         \
      const TX *query, const TX *key, const TX *value, TX *out, TX *keys, TX *values,         \
      const TW *query_weight, const TW *key_weight, const int *positions,                     \
      const float *frequencies, const int *slots, HeadsShape s, int team) {                             \
    const TX *const from[3] = {query, key, value};                                            \
    TX *const to[3] = {out, keys, values};                                                    \
    const TW *const weights[2] = {query_weight, key_weight};                                  \
    store_heads(from, to, weights, positions, frequencies, slots, s, team);                         \
  }
#define DEFINE(NAME, T)                                                                       \
  DEFINE_WEIGHTED(NAME, T, f32, float)                                                        \
  DEFINE_WEIGHTED(NAME, T, f16, half_t)                                                       \
  DEFINE_WEIGHTED(NAME, T, bf16, bf16_t)                                                      \
  NN_KERNEL nn_add_gated_##NAME(const T *x, const T *y, const T *gate, T *out, int64 count,   \
                                int dim) {                                                    \
    add_gated(x, y, gate, out, count, dim);                                                   \
  }                                                                                           \
  NN_KERNEL nn_rates_##NAME(const T *learn, const T *forget, const float *bias,               \
                            const float *scale, float *decay, float *rate, int64 count,       \
                            int heads, int64 learn_step, int64 forget_step) {                 \
    rates(learn, forget, bias, scale, decay, rate, count, heads, learn_step, forget_step);    \
  }
NN_FOR_FLOATS(DEFINE)
