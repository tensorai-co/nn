#pragma once
#include "sequences.h"

// Both have the same layout as in the backend.
template <typename T>
struct AttentionMemory {
  const T *query, *key, *value;
  T *out;
  const unsigned char *mask;  // or null
  const T *sink;              // or null
  const T *bias;              // or null, see `bias_of`
  const unsigned char *chosen;  // or null, see `Rows::chosen`
  const int *pages;           // or null, and so is `sequences`
  const int *sequences;
};
struct AttentionShape {
  // Steps between batches, heads and rows, which may be 0
  int64 mask[2], key[3], value[3], sink[3];
  int64 rows;  // of all batches and heads
  // `causal` is 2 if that is so even for sequences that see ahead.
  int heads, key_heads, length, key_length, dim, value_dim, causal, window;
  float scale;
  float limit;  // or 0, see `limited`
  int distances;  // the columns of `bias`
  int blocks, block_size;  // the columns of `chosen`, and how many keys each one is for
  int page_length, page_columns, sequence_count;
  // How a block splits the work, see `Rows`. `tile_column` is that of `sequences`.
  int shared, tile, tile_column;
};

// The query rows that a block works on, and where their keys are. All rows are
// from one sequence: from one batch, or with pages, from one part of the rows.
//
// Several query heads may share the same keys. A block can work on `s.shared` of
// them, so that it reads their keys and values only once. It has up to `s.tile`
// positions of the sequence, and one row of each head for each position:
// position 0 of all heads, then position 1, and so on.
template <bool PAGED>
struct Rows {
  int count;           // how many rows the block has
  int length;          // how many positions of the sequence are queries
  int key_length;      // and how many keys it has
  int64 key, value;    // where the keys and values start
  int batch, head;     // the first head
  int first;           // the first position in the sequence
  int64 before;        // the row of both, counted over all batches and heads
  bool causal;         // whether each position sees only itself and earlier ones
  const int *pages;

  template <typename T>
  NN_FN Rows(const AttentionMemory<T> &m, const AttentionShape &s, int block, int blocks) {
    const int groups = s.heads / s.shared;
    int start = 0;
    if (PAGED) {
      const int tiles = blocks / groups, tile = block % tiles;
      const int index = sequence_of(m.sequences, s.sequence_count, tile, s.tile_column);
      const int *sequence = m.sequences + index * SEQUENCE_COLUMNS;
      batch = 0;
      head = block / tiles * s.shared;
      first = (tile - sequence[s.tile_column]) * s.tile;
      start = sequence[0];
      length = sequence[1];
      key_length = sequence[2];
      causal = s.causal == 2 || (s.causal && !sequence[SEES_AHEAD]);
      pages = m.pages + (int64)index * s.page_columns;
    } else {
      const int tiles = (s.length + s.tile - 1) / s.tile;
      batch = block / tiles / groups;
      head = block / tiles % groups * s.shared;
      first = block % tiles * s.tile;
      length = s.length;
      key_length = s.key_length;
      causal = s.causal;
      pages = nullptr;
    }
    count = min(s.tile, length - first) * s.shared;
    before = ((int64)batch * s.heads + head) * s.length + start + first;
    const int key_head = head / (s.heads / s.key_heads);
    key = batch * s.key[0] + key_head * s.key[1];
    value = batch * s.value[0] + key_head * s.value[1];
  }

  // The position of row i of the block in its sequence
  NN_FN int position(const AttentionShape &s, int i) const { return first + i / s.shared; }
  // Where row i is, counted over all batches and heads
  NN_FN int64 row(const AttentionShape &s, int i) const {
    return before + (int64)(i % s.shared) * s.length + i / s.shared;
  }
  // What the mask says about the keys of row i
  template <typename T>
  NN_FN const unsigned char *mask(const AttentionMemory<T> &m, const AttentionShape &s, int i) const {
    return m.mask + batch * s.mask[0] + (head + i % s.shared) * s.mask[1] +
           (int64)position(s, i) * s.key_length;
  }

  // Which blocks of keys row i sees. All heads see the same ones.
  template <typename T>
  NN_FN const unsigned char *chosen(const AttentionMemory<T> &m, const AttentionShape &s,
                                    int i) const {
    return m.chosen + (before % s.length + i / s.shared) * s.blocks;
  }

  // Position i of the sequence sees the keys from `low(i)` to before `high(i)`.
  NN_FN int high(const AttentionShape &s, int i) const {
    return causal ? min(key_length, i + 1 + key_length - length) : key_length;
  }
  NN_FN int low(const AttentionShape &s, int i) const {
    return s.window ? max(0, i + 1 + key_length - length - s.window) : 0;
  }
  // Where key i of the sequence is.
  NN_FN int64 slot(const AttentionShape &s, int i) const {
    return PAGED ? (int64)pages[i / s.page_length] * s.page_length + i % s.page_length : i;
  }
};

// Whether a row sees a key, if `chosen` is what it has in the table. The keys after the last
// block are always seen.
NN_FN bool is_chosen(const AttentionShape &s, const unsigned char *chosen, int key) {
  const int block = key / s.block_size;
  return block >= s.blocks || chosen[block];
}

// A score after scaling, if they have a limit.
NN_FN float limited(const AttentionShape &s, float score) {
  return s.limit > 0.0f ? s.limit * tanhf(score / s.limit) : score;
}

// What to add to the score of a key that is `distance` before the last one that the row sees.
// The row is counted over all batches and heads.
template <typename T>
NN_FN float bias_of(const AttentionMemory<T> &m, const AttentionShape &s, int64 row, int distance) {
  const bool is_near = distance >= 0 && distance < s.distances;
  return is_near ? to_float(m.bias[row * s.distances + distance]) : 0.0f;
}

// The score of the sink for a row, counted over all batches and heads.
template <typename T>
NN_FN float sink_score(const AttentionMemory<T> &m, const AttentionShape &s, int64 row) {
  const int64 block = row / s.length;
  return to_float(m.sink[block / s.heads * s.sink[0] + block % s.heads * s.sink[1] +
                         row % s.length * s.sink[2]]);
}
