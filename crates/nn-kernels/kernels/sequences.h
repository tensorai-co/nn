#pragma once
#include "gpu.h"

// The table that describes the sequences of a step. Each row has the first row of
// the inputs, how many rows, how many positions with the earlier ones, and the slot
// of the state. Then the first tile, if the rows are split into tiles of 2, 4, and
// so on up to 128. The last one is not 0 if all new positions see each other.
#define SEQUENCE_COLUMNS 12
#define SEES_AHEAD 11

// The sequence that a row belongs to, or a tile, if `column` is that of its size.
NN_FN int sequence_of(const int *sequences, int count, int row, int column = 0) {
  int low = 0, high = count - 1;  // the last sequence that starts in time
  while (low < high) {
    const int middle = (low + high + 1) / 2;
    if (sequences[middle * SEQUENCE_COLUMNS + column] <= row)
      low = middle;
    else
      high = middle - 1;
  }
  return low;
}
