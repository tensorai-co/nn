#pragma once
#include "gpu.h"

// Kernels for layers that remember something of a fixed size for each sequence.

// One row of `sequences`: the first row of the inputs, how many rows, how many
// positions with the earlier ones, two tiles, and the slot of the state.
struct Sequence {
  int first, rows, length, slot;

  NN_FN Sequence(const int *sequences, int index) {
    const int *row = sequences + index * 6;
    first = row[0];
    rows = row[1];
    length = row[2];
    slot = row[5];
  }
  // Without earlier positions, the slot still has what somebody else left there.
  NN_FN bool is_new() const { return rows == length; }
};

// The sequence that a row belongs to.
NN_FN int sequence_of(const int *sequences, int count, int row) {
  int low = 0, high = count - 1;
  while (low < high) {
    const int middle = (low + high + 1) / 2;
    if (sequences[middle * 6] <= row)
      low = middle;
    else
      high = middle - 1;
  }
  return low;
}
