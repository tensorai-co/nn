#pragma once
#include "gpu.h"

// Both have the same layout as in the backend.
template <typename T>
struct AttentionMemory {
  const T *query, *key, *value;
  T *out;
  const unsigned char *mask;  // or null
  const T *sink;              // or null
  const int *pages;           // or null, and so is `sequences`
  const int *sequences;
};
struct AttentionShape {
  // Steps between batches, heads and rows, which may be 0
  int64 mask[2], key[3], value[3], sink[3];
  int64 rows;  // of all batches and heads
  int heads, key_heads, length, key_length, dim, value_dim, causal, window;
  float scale;
  int page_length, page_columns, sequence_count;
};

// The query rows that a block works on, and where their keys are. All rows are
// from one sequence: from one batch, or with pages, from one part of the rows.
template <bool PAGED>
struct Rows {
  int64 before;     // rows of other blocks in front of the first one
  int first;        // the first one in its sequence
  int length;       // how many rows the sequence has
  int key_length;   // and how many keys
  int64 key, value;  // where they start
  const int *pages;
  int page_length;

  // Block `block` has rows of a tile that is `size` rows long. `column` tells
  // where to find the tiles in `sequences`.
  template <typename T>
  NN_FN Rows(const AttentionMemory<T> &m, const AttentionShape &s, int block, int blocks, int size,
             int column) {
    int batch = 0, head;
    if (PAGED) {
      const int tiles = blocks / s.heads, tile = block % tiles;
      head = block / tiles;
      int low = 0, high = s.sequence_count - 1;  // the last sequence that starts in time
      while (low < high) {
        const int middle = (low + high + 1) / 2;
        if (m.sequences[middle * 6 + column] <= tile)
          low = middle;
        else
          high = middle - 1;
      }
      const int *sequence = m.sequences + low * 6;
      first = (tile - sequence[column]) * size;
      length = sequence[1];
      key_length = sequence[2];
      before = (int64)head * s.length + sequence[0] + first;
      pages = m.pages + (int64)low * s.page_columns;
    } else {
      const int tiles = (s.length + size - 1) / size;
      head = block / tiles % s.heads;
      batch = block / tiles / s.heads;
      first = block % tiles * size;
      length = s.length;
      key_length = s.key_length;
      before = ((int64)batch * s.heads + head) * s.length + first;
      pages = nullptr;
    }
    page_length = s.page_length;
    const int key_head = head / (s.heads / s.key_heads);
    key = batch * s.key[0] + key_head * s.key[1];
    value = batch * s.value[0] + key_head * s.value[1];
  }

  // Row i of the sequence sees the keys from `low(i)` to before `high(i)`.
  NN_FN int high(const AttentionShape &s, int i) const {
    return s.causal ? min(key_length, i + 1 + key_length - length) : key_length;
  }
  NN_FN int low(const AttentionShape &s, int i) const {
    return s.window ? max(0, i + 1 + key_length - length - s.window) : 0;
  }
  // Where key i of the sequence is.
  NN_FN int64 slot(int i) const {
    return PAGED ? (int64)pages[i / page_length] * page_length + i % page_length : i;
  }
};

// The score of the sink for a row, counted over all batches and heads.
template <typename T>
NN_FN float sink_score(const AttentionMemory<T> &m, const AttentionShape &s, int64 row) {
  const int64 block = row / s.length;
  return to_float(m.sink[block / s.heads * s.sink[0] + block % s.heads * s.sink[1] +
                         row % s.length * s.sink[2]]);
}
