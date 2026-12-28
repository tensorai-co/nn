#include "gpu.h"

// Merge sort of each row, which keeps the order of equal values. First each
// block sorts one part of a row in shared memory. Then sorted runs are merged
// in pairs until one is left. Each block finds out on its own where its part of
// the result starts in both runs, and so does each of its threads.
#define THREADS 256
#define SHARE 8  // entries for each thread
#define PART (THREADS * SHARE)

// The key grows in the order of the result.
struct Entry {
  unsigned key;
  int index;
};

NN_FN unsigned sort_key(float x, bool descending) {
  if (isnan(x)) return 0xffffffff;
  const unsigned bits = x == 0.0f ? 0 : __float_as_uint(x);
  const unsigned key = bits >> 31 ? ~bits : bits | 0x80000000;
  return descending ? ~key : key;
}
NN_FN unsigned sort_key(half_t x, bool descending) { return sort_key(to_float(x), descending); }
NN_FN unsigned sort_key(bf16_t x, bool descending) { return sort_key(to_float(x), descending); }
NN_FN unsigned sort_key(int x, bool descending) {
  const unsigned key = (unsigned)x ^ 0x80000000;
  return descending ? ~key : key;
}

// How many of the first `done` entries of the result come from `a`.
NN_FN int split(const Entry *a, int a_size, const Entry *b, int b_size, int done) {
  int low = max(0, done - b_size), high = min(done, a_size);
  while (low < high) {
    const int middle = (low + high) / 2;
    if (a[middle].key <= b[done - 1 - middle].key)
      low = middle + 1;
    else
      high = middle;
  }
  return low;
}

// Writes the `count` entries of the result that come after the first `done`.
NN_FN void merge(const Entry *a, int a_size, const Entry *b, int b_size, int done, int count,
                 Entry *out) {
  int at_a = split(a, a_size, b, b_size, done), at_b = done - at_a;
  for (int k = 0; k < count; k++) {
    const bool take_a = at_b >= b_size || (at_a < a_size && a[at_a].key <= b[at_b].key);
    out[k] = take_a ? a[at_a++] : b[at_b++];
  }
}

// Where the work of a block is.
struct Part {
  int64 row;
  int start, count;
  NN_FN Part(int size) {
    const int parts = (size + PART - 1) / PART;
    row = (int64)(blockIdx.x / parts) * size;
    start = blockIdx.x % parts * PART;
    count = min(PART, size - start);
  }
};

template <typename T>
NN_FN void sort_parts(const T *x, Entry *out, int size, bool descending) {
  __shared__ Entry shared[2][PART];
  const Part part(size);
  const int first = threadIdx.x * SHARE, count = min(SHARE, max(0, part.count - first));
  Entry *from = shared[0], *to = shared[1];
  for (int k = 0; k < count; k++) {
    const int index = part.start + first + k;
    const Entry next = {sort_key(x[part.row + index], descending), index};
    int at = first + k;
    for (; at > first && from[at - 1].key > next.key; at--) from[at] = from[at - 1];
    from[at] = next;
  }
  for (int width = SHARE; width < part.count; width *= 2) {
    __syncthreads();
    const int pair = first / width / 2 * 2 * width;
    const int a_size = min(width, max(0, part.count - pair));
    const int b_size = min(width, max(0, part.count - pair - width));
    merge(from + pair, a_size, from + pair + width, b_size, first - pair, count, to + first);
    Entry *const swap = from;
    from = to;
    to = swap;
  }
  __syncthreads();
  for (int k = threadIdx.x; k < part.count; k += blockDim.x)
    out[part.row + part.start + k] = from[k];
}

// Merges runs of `width` entries.
NN_KERNEL nn_sort_merge(const Entry *x, Entry *out, int size, int width) {
  __shared__ Entry shared[PART];
  __shared__ int splits[2];
  const Part part(size);
  const int pair = part.start / width / 2 * 2 * width;
  const Entry *a = x + part.row + pair, *b = a + width;
  const int a_size = min(width, size - pair), b_size = min(width, max(0, size - pair - width));
  const int done = part.start - pair;
  if (threadIdx.x < 2)
    splits[threadIdx.x] = split(a, a_size, b, b_size, done + threadIdx.x * part.count);
  __syncthreads();
  // Only these entries can end up in this part.
  const int from_a = splits[1] - splits[0], from_b = part.count - from_a;
  for (int k = threadIdx.x; k < part.count; k += blockDim.x)
    shared[k] = k < from_a ? a[splits[0] + k] : b[done - splits[0] + k - from_a];
  __syncthreads();
  const int first = threadIdx.x * SHARE, count = min(SHARE, max(0, part.count - first));
  Entry merged[SHARE];
  if (count > 0) merge(shared, from_a, shared + from_a, from_b, first, count, merged);
  __syncthreads();
  for (int k = 0; k < count; k++) shared[first + k] = merged[k];
  __syncthreads();
  for (int k = threadIdx.x; k < part.count; k += blockDim.x)
    out[part.row + part.start + k] = shared[k];
}

NN_KERNEL nn_sort_finish(const Entry *x, int *out, int64 count) {
  for (int64 i = first_item(); i < count; i += item_step()) out[i] = x[i].index;
}

#define DEFINE(NAME, T)                                                                  \
  NN_KERNEL nn_sort_start_##NAME(const T *x, Entry *out, int size, int descending) {      \
    sort_parts(x, out, size, descending);                                                 \
  }
NN_FOR_FLOATS(DEFINE)
DEFINE(i32, int)
