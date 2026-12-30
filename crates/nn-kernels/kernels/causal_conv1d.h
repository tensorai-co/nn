#include "recurrent.h"

// Adds up the last `size` rows of a sequence, each times a row of the weight.
// Earlier rows are in `state`, which is `[slots, size - 1, channels]`.

// The rows of x are `step` apart. With `silu`, that is applied to the sums.
NN_FN float finish(float sum, bool silu) { return silu ? sum / (1.0f + expf(-sum)) : sum; }

// Where position `at` of the new rows is, or null for zeros. Before the first
// one, `at` is negative.
template <typename T>
NN_FN const T *row_at(const T *x, int64 step, const T *state, const Sequence &sequence, int at,
                      int size, int channels) {
  if (at >= 0) return x + (sequence.first + at) * step;
  if (sequence.is_new()) return nullptr;
  return state + ((int64)sequence.slot * (size - 1) + size - 1 + at) * channels;
}

// One block for each row.
template <typename T>
NN_FN void causal_conv1d(const T *x, int64 step, const T *weight, const T *state, const int *sequences,
                         T *out, int count, int size, int channels, bool silu) {
  const int row = blockIdx.x;
  const Sequence sequence(sequences, sequence_of(sequences, count, row));
  out += (int64)row * channels;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float sum = 0.0f;
    for (int k = 0; k < size; k++) {
      const T *from = row_at(x, step, state, sequence, row - sequence.first - (size - 1) + k, size, channels);
      if (from) sum += to_float(from[c]) * to_float(weight[(int64)k * channels + c]);
    }
    out[c] = from_float<T>(finish(sum, silu));
  }
}

// The same for 8 channels at a time. Each thread computes 8 channels of one row, so there
// is a column of blocks for each row.
template <typename T>
NN_FN void sum_eight(const T *x, int64 step, const T *weight, const T *state, const Sequence &sequence,
                     T *out, int row, int size, int channels, int c, bool silu) {
  float sum[8] = {}, a[8], b[8];
  for (int k = 0; k < size; k++) {
    const T *from = row_at(x, step, state, sequence, row - (size - 1) + k, size, channels);
    if (!from) continue;
    read_eight(from + c, a);
    read_eight(weight + (int64)k * channels + c, b);
    #pragma unroll
    for (int i = 0; i < 8; i++) sum[i] += a[i] * b[i];
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) sum[i] = finish(sum[i], silu);
  write_eight(out + (int64)(sequence.first + row) * channels + c, sum);
}
NN_FN int first_channel() { return (blockIdx.y * blockDim.x + threadIdx.x) * 8; }

template <typename T>
NN_FN void causal_conv1d_eight(const T *x, int64 step, const T *weight, const T *state, const int *sequences,
                               T *out, int count, int size, int channels, bool silu) {
  const int row = blockIdx.x, c = first_channel();
  if (c >= channels) return;
  const Sequence sequence(sequences, sequence_of(sequences, count, row));
  sum_eight(x, step, weight, state, sequence, out, row - sequence.first, size, channels, c, silu);
}

template <typename T>
NN_FN void keep_eight(const T *x, int64 step, T *state, const Sequence &sequence, int size, int channels, int c) {
  if (sequence.rows == 0) return;
  T *to = state + (int64)sequence.slot * (size - 1) * channels + c;
  float values[8];
  // Later rows move to earlier places, so nothing is lost on the way.
  for (int k = 0; k < size - 1; k++) {
    const T *from = row_at(x, step, state, sequence, sequence.rows - (size - 1) + k, size, channels);
    if (from) read_eight(from + c, values);
    else for (int i = 0; i < 8; i++) values[i] = 0.0f;
    write_eight(to + (int64)k * channels, values);
  }
}

// Everything for 8 channels of a sequence, with a column of blocks for each sequence. This
// saves a kernel if there are few rows. Nobody else uses these channels of the state.
template <typename T>
NN_FN void causal_conv1d_all(const T *x, int64 step, const T *weight, T *state, const int *sequences,
                             T *out, int size, int channels, bool silu) {
  const int c = first_channel();
  if (c >= channels) return;
  const Sequence sequence(sequences, blockIdx.x);
  for (int row = 0; row < sequence.rows; row++)
    sum_eight(x, step, weight, (const T *)state, sequence, out, row, size, channels, c, silu);
  keep_eight(x, step, state, sequence, size, channels, c);
}

// Keeps the last `size - 1` rows for the next time. One block for each sequence.
template <typename T>
NN_FN void causal_conv1d_keep(const T *x, int64 step, T *state, const int *sequences, int size, int channels) {
  const Sequence sequence(sequences, blockIdx.x);
  if (sequence.rows == 0) return;
  T *to = state + (int64)sequence.slot * (size - 1) * channels;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    // Later rows move to earlier places, so nothing is lost on the way.
    for (int k = 0; k < size - 1; k++) {
      const T *from = row_at(x, step, state, sequence, sequence.rows - (size - 1) + k, size, channels);
      to[(int64)k * channels + c] = from ? from[c] : from_float<T>(0.0f);
    }
  }
}

#define DEFINE(NAME, T)                                                                         \
  NN_KERNEL nn_causal_conv1d_##NAME(const T *x, int64 step, const T *weight, const T *state,                \
                                    const int *sequences, T *out, int count, int size,          \
                                    int channels, int silu) {                                   \
    causal_conv1d(x, step, weight, state, sequences, out, count, size, channels, silu);                     \
  }                                                                                             \
  NN_KERNEL nn_causal_conv1d_eight_##NAME(const T *x, int64 step, const T *weight, const T *state,          \
                                          const int *sequences, T *out, int count, int size,    \
                                          int channels, int silu) {                             \
    causal_conv1d_eight(x, step, weight, state, sequences, out, count, size, channels, silu);               \
  }                                                                                             \
  NN_KERNEL nn_causal_conv1d_keep_##NAME(const T *x, int64 step, T *state, const int *sequences, int size,  \
                                         int channels) {                                        \
    causal_conv1d_keep(x, step, state, sequences, size, channels);                                    \
  }                                                                                             \
  NN_KERNEL nn_causal_conv1d_keep_eight_##NAME(const T *x, int64 step, T *state,                \
                                               const int *sequences, int size, int channels) {  \
    const int c = first_channel();                                                              \
    if (c < channels)                                                                           \
      keep_eight(x, step, state, Sequence(sequences, blockIdx.x), size, channels, c);           \
  }                                                                                             \
  NN_KERNEL nn_causal_conv1d_all_##NAME(const T *x, int64 step, const T *weight, T *state,      \
                                        const int *sequences, T *out, int size, int channels, int silu) { \
    causal_conv1d_all(x, step, weight, state, sequences, out, size, channels, silu);                  \
  }
NN_FOR_FLOATS(DEFINE)
