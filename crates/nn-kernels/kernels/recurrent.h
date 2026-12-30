#pragma once
#include "sequences.h"

// Kernels for layers that remember something of a fixed size for each sequence.

// One row of `sequences`.
struct Sequence {
  int first, rows, length, slot;

  NN_FN Sequence(const int *sequences, int index) {
    const int *row = sequences + index * SEQUENCE_COLUMNS;
    first = row[0];
    rows = row[1];
    length = row[2];
    slot = row[3];
  }
  // Without earlier positions, the slot still has what somebody else left there.
  NN_FN bool is_new() const { return rows == length; }
};
