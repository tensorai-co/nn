#include "recurrent.h"

// Adds up the last `size` rows of a sequence, each times a row of the weight.
// Earlier rows are in `state`, which is `[slots, size - 1, channels]`.

// The rows of x are `step` apart.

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
                         T *out, int count, int size, int channels) {
  const int row = blockIdx.x;
  const Sequence sequence(sequences, sequence_of(sequences, count, row));
  out += (int64)row * channels;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float sum = 0.0f;
    for (int k = 0; k < size; k++) {
      const T *from = row_at(x, step, state, sequence, row - sequence.first - (size - 1) + k, size, channels);
      if (from) sum += to_float(from[c]) * to_float(weight[(int64)k * channels + c]);
    }
    out[c] = from_float<T>(sum);
  }
}

template <typename T>
NN_FN void causal_conv1d_eight(const T *x, int64 step, const T *weight, const T *state, const int *sequences,
                               T *out, int count, int size, int channels) {
  const int row = blockIdx.x;
  const Sequence sequence(sequences, sequence_of(sequences, count, row));
  out += (int64)row * channels;
  for (int c = threadIdx.x * 8; c < channels; c += blockDim.x * 8) {
    float sum[8] = {}, a[8], b[8];
    for (int k = 0; k < size; k++) {
      const T *from = row_at(x, step, state, sequence, row - sequence.first - (size - 1) + k, size, channels);
      if (!from) continue;
      read_eight(from + c, a);
      read_eight(weight + (int64)k * channels + c, b);
      #pragma unroll
      for (int i = 0; i < 8; i++) sum[i] += a[i] * b[i];
    }
    write_eight(out + c, sum);
  }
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
                                    int channels) {                                             \
    causal_conv1d(x, step, weight, state, sequences, out, count, size, channels);                     \
  }                                                                                             \
  NN_KERNEL nn_causal_conv1d_eight_##NAME(const T *x, int64 step, const T *weight, const T *state,          \
                                          const int *sequences, T *out, int count, int size,    \
                                          int channels) {                                       \
    causal_conv1d_eight(x, step, weight, state, sequences, out, count, size, channels);               \
  }                                                                                             \
  NN_KERNEL nn_causal_conv1d_keep_##NAME(const T *x, int64 step, T *state, const int *sequences, int size,  \
                                         int channels) {                                        \
    causal_conv1d_keep(x, step, state, sequences, size, channels);                                    \
  }
NN_FOR_FLOATS(DEFINE)
