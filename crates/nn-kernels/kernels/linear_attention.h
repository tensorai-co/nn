#include "recurrent.h"

// Two rules for the state share the first two kernels. With `CORRECTS`, keys and queries are
// scaled to a length of 1, and the state only takes in how far it is from the value.
// Otherwise it takes in the whole value. With `EACH`, `decay` has a number for each value of
// a key, and not only one for each head.

// `S` is the type of the state.
template <typename T, typename S>
struct TableMemory {
  const T *query;
  const T *key;
  const T *value;
  const float *decay;
  const float *rate;
  S *state;
  T *out;
  const int *sequences;
};

struct TableShape {
  int64 query[2], key[2], value[2];  // strides of the rows and the heads
  int heads, key_heads, key_dim, value_dim;
};

// The most values in a key
#define NN_LARGEST_KEY 1024

NN_FN float sum_of_warp(float value) {
  #pragma unroll
  for (int step = 16; step > 0; step /= 2) value += __shfl_xor_sync(0xffffffff, value, step);
  return value;
}

// Where the parts for one head of one sequence are, and for 32 columns of it.
template <typename T, typename S>
struct TablePlace {
  Sequence sequence;
  int head, column;
  const T *query, *key, *value;
  const float *decay, *rate;
  S *state;
  T *out;

  NN_FN TablePlace(const TableMemory<T, S> &m, const TableShape &s, int index, int lane, bool each)
      : sequence(m.sequences, index / ((s.value_dim + 31) / 32) / s.heads) {
    const int parts = (s.value_dim + 31) / 32;
    head = index / parts % s.heads;
    column = index % parts * 32 + lane;
    const int key_head = head / (s.heads / s.key_heads), at = has_column(s) ? column : 0;
    query = m.query + sequence.first * s.query[0] + key_head * s.query[1];
    key = m.key + sequence.first * s.key[0] + key_head * s.key[1];
    value = m.value + sequence.first * s.value[0] + head * s.value[1] + at;
    const int64 place = (int64)sequence.first * s.heads + head;
    decay = m.decay + place * (each ? s.key_dim : 1);
    rate = m.rate + place;
    out = m.out + place * s.value_dim + at;
    state = m.state + ((int64)sequence.slot * s.heads + head) * s.key_dim * s.value_dim + at;
  }
  NN_FN bool has_column(const TableShape &s) const { return column < s.value_dim; }
  template <bool EACH>
  NN_FN void next(const TableShape &s) {
    query += s.query[0];
    key += s.key[0];
    value += s.value[0];
    decay += (int64)s.heads * (EACH ? s.key_dim : 1);
    rate += s.heads;
    out += (int64)s.heads * s.value_dim;
  }
};

// What the values of a key and a query add up to.
struct TableSums {
  float keys, queries, both, known, found;
};

// One block of 32 threads for each 32 columns of a state. A column depends on
// no other one, so each thread takes one, and goes through all rows.
template <bool CORRECTS, bool EACH, typename T, typename S>
NN_FN void linear_attention(const TableMemory<T, S> &m, const TableShape &s) {
  __shared__ float2 row[NN_LARGEST_KEY];  // key and query
  const int dim = s.key_dim;
  TablePlace<T, S> at(m, s, blockIdx.x, threadIdx.x, EACH);
  const bool is_new = at.sequence.is_new();
  const float scale = 1.0f / sqrtf(dim);

  for (int t = 0; t < at.sequence.rows; t++) {
    TableSums sums = {};
    for (int i = threadIdx.x; i < dim; i += 32) {
      const float2 pair = {to_float(at.key[i]), to_float(at.query[i])};
      sums.keys += pair.x * pair.x;
      sums.queries += pair.y * pair.y;
      sums.both += pair.x * pair.y;
      row[i] = pair;
    }
    float keys = 1.0f, queries = 1.0f;
    if (CORRECTS) {
      keys = 1.0f / sqrtf(sum_of_warp(sums.keys) + 1e-6f);
      queries = scale / sqrtf(sum_of_warp(sums.queries) + 1e-6f);
    }
    const float both = sum_of_warp(sums.both) * keys * queries;
    __syncthreads();
    if (at.has_column(s)) {
      const bool is_empty = is_new && t == 0;
      // What the state says for this key and for this query
      for (int i = 0; i < dim; i++) {
        float old = is_empty ? 0.0f : to_float(at.state[(int64)i * s.value_dim]);
        if (EACH) old *= at.decay[i];
        sums.known += row[i].x * old;
        sums.found += row[i].y * old;
      }
      const float keep = EACH ? 1.0f : *at.decay;
      const float known = CORRECTS ? sums.known * keys * keep : 0.0f;
      const float change = (to_float(*at.value) - known) * *at.rate;
      for (int i = 0; i < dim; i++) {
        S &value = at.state[(int64)i * s.value_dim];
        const float old = is_empty ? 0.0f : to_float(value) * (EACH ? at.decay[i] : keep);
        value = from_float<S>(old + row[i].x * change * keys);
      }
      *at.out = from_float<T>(sums.found * queries * keep + both * change);
    }
    __syncthreads();
    at.template next<EACH>(s);
  }
}

// The same for keys of 32, 64 or up to 256 values that are read 8 at a time. For each
// 32 of them, 32 more threads share the work. So each one can keep its part of the
// column in registers, and only has to wait for the others once for each row.
template <bool CORRECTS, bool EACH, typename T, typename S>
NN_FN void linear_attention_split(const TableMemory<T, S> &m, const TableShape &s) {
  // Two of them take turns, so that nobody has to wait before writing.
  __shared__ TableSums shared[2][8][32];
  const int lane = threadIdx.x % 32, part = threadIdx.x / 32, parts = s.key_dim / 32;
  TablePlace<T, S> at(m, s, blockIdx.x, lane, EACH);
  const int rows = at.sequence.rows;
  if (rows == 0) return;
  const bool is_new = at.sequence.is_new(), has_column = at.has_column(s);
  const float scale = 1.0f / sqrtf(s.key_dim);

  S *state = at.state + (int64)part * 32 * s.value_dim;
  float column[32];
  #pragma unroll
  for (int i = 0; i < 32; i++) column[i] = is_new ? 0.0f : to_float(state[(int64)i * s.value_dim]);

  float next_key[4][8], next_query[4][8], next_value, next_decay[EACH ? 32 : 1];
  const auto read = [&] {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      read_eight(at.key + part * 32 + i * 8, next_key[i]);
      read_eight(at.query + part * 32 + i * 8, next_query[i]);
    }
    next_value = to_float(*at.value);
    #pragma unroll
    for (int i = 0; i < (EACH ? 32 : 1); i++) next_decay[i] = at.decay[EACH ? part * 32 + i : 0];
  };
  read();
  for (int t = 0; t < rows; t++) {
    float key[32], query[32];
    TableSums sums = {};
    #pragma unroll
    for (int i = 0; i < 32; i++) {
      key[i] = next_key[i / 8][i % 8];
      query[i] = next_query[i / 8][i % 8];
      if (EACH) column[i] *= next_decay[i];
      sums.keys += key[i] * key[i];
      sums.queries += query[i] * query[i];
      sums.both += key[i] * query[i];
      sums.known += key[i] * column[i];
      sums.found += query[i] * column[i];
    }
    const float value = next_value, keep = EACH ? 1.0f : next_decay[0], rate = *at.rate;
    T *out = at.out;
    // The next row can arrive while the threads wait for each other.
    if (t + 1 < rows) {
      at.template next<EACH>(s);
      read();
    }
    shared[t % 2][part][lane] = sums;
    __syncthreads();
    sums = shared[t % 2][0][lane];
    #pragma unroll
    for (int other = 1; other < 8; other++) {
      if (other >= parts) break;
      const TableSums more = shared[t % 2][other][lane];
      sums.keys += more.keys;
      sums.queries += more.queries;
      sums.both += more.both;
      sums.known += more.known;
      sums.found += more.found;
    }
    const float keys = CORRECTS ? 1.0f / sqrtf(sums.keys + 1e-6f) : 1.0f;
    const float queries = CORRECTS ? scale / sqrtf(sums.queries + 1e-6f) : 1.0f;
    // What the state says for this key and for this query
    const float known = CORRECTS ? sums.known * keys * keep : 0.0f;
    const float change = (value - known) * rate;
    if (part == 0 && has_column) {
      const float result = sums.found * keep + sums.both * keys * change;
      *out = from_float<T>(result * queries);
    }
    const float step = change * keys;
    #pragma unroll
    for (int i = 0; i < 32; i++) column[i] = column[i] * keep + key[i] * step;
  }
  if (!has_column) return;
  #pragma unroll
  for (int i = 0; i < 32; i++) state[(int64)i * s.value_dim] = from_float<S>(column[i]);
}

// The most values in a key where each of them fades on its own
#define NN_LARGEST_EACH 128

// Many heads with one column each, and the same key and query for all of them. Each value
// of a column fades at its own speed. `decay` has these speeds, for all rows alike. One
// thread for each head.
template <typename T, typename S>
NN_FN void selective_scan_each(const TableMemory<T, S> &m, const TableShape &s) {
  __shared__ float columns[NN_LARGEST_EACH][32], speeds[NN_LARGEST_EACH][32];
  const int blocks = (s.heads + 31) / 32, lane = threadIdx.x, dim = s.key_dim;
  const int head = blockIdx.x % blocks * 32 + lane;
  const Sequence sequence(m.sequences, blockIdx.x / blocks);
  if (head >= s.heads || sequence.rows == 0) return;

  S *state = m.state + ((int64)sequence.slot * s.heads + head) * dim;
  for (int i = 0; i < dim; i++) {
    columns[i][lane] = sequence.is_new() ? 0.0f : to_float(state[i]);
    speeds[i][lane] = m.decay[(int64)head * dim + i];
  }
  const T *query = m.query + sequence.first * s.query[0];
  const T *key = m.key + sequence.first * s.key[0];
  const T *value = m.value + sequence.first * s.value[0] + head * s.value[1];
  const float *rate = m.rate + (int64)sequence.first * s.heads + head;
  T *out = m.out + (int64)sequence.first * s.heads + head;
  for (int t = 0; t < sequence.rows; t++) {
    const float length = *rate, change = to_float(*value) * length;
    float found = 0.0f;
    for (int i = 0; i < dim; i++) {
      const float keep = expf(length * speeds[i][lane]);
      const float now = columns[i][lane] * keep + to_float(key[i]) * change;
      columns[i][lane] = now;
      found += to_float(query[i]) * now;
    }
    *out = from_float<T>(found);
    query += s.query[0];
    key += s.key[0];
    value += s.value[0];
    rate += s.heads;
    out += s.heads;
  }
  for (int i = 0; i < dim; i++) state[i] = from_float<S>(columns[i][lane]);
}

#define DEFINE_STATE(NAME, T, S)                                                \
  NN_KERNEL nn_gated_delta_##NAME(TableMemory<T, S> m, TableShape s) {          \
    linear_attention<true, false>(m, s);                                        \
  }                                                                             \
  NN_KERNEL nn_gated_delta_each_##NAME(TableMemory<T, S> m, TableShape s) {     \
    linear_attention<true, true>(m, s);                                         \
  }                                                                             \
  NN_KERNEL nn_gated_delta_each_split_##NAME(TableMemory<T, S> m, TableShape s) { \
    linear_attention_split<true, true>(m, s);                                   \
  }                                                                             \
  NN_KERNEL nn_gated_delta_split_##NAME(TableMemory<T, S> m, TableShape s) {    \
    linear_attention_split<true, false>(m, s);                                  \
  }                                                                             \
  NN_KERNEL nn_selective_scan_##NAME(TableMemory<T, S> m, TableShape s) {       \
    linear_attention<false, false>(m, s);                                       \
  }                                                                             \
  NN_KERNEL nn_selective_scan_split_##NAME(TableMemory<T, S> m, TableShape s) { \
    linear_attention_split<false, false>(m, s);                                 \
  }                                                                             \
  NN_KERNEL nn_selective_scan_each_##NAME(TableMemory<T, S> m, TableShape s) {  \
    selective_scan_each(m, s);                                                  \
  }
#define DEFINE(NAME, T)               \
  DEFINE_STATE(NAME##_f32, T, float)  \
  DEFINE_STATE(NAME##_f16, T, half_t)
NN_FOR_FLOATS(DEFINE)
