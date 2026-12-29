#include "gpu.h"

// Also `MOST_GROUPS` in the backend.
#define MOST_GROUPS 1024

// Puts rows with the same group next to each other in `order`, and cuts that list
// into parts of up to `size` rows with one group each. A part is {first, last,
// group}. The group is -1 if there is none with that number. Parts that are not
// needed are empty. Runs in a single block.
NN_KERNEL nn_group_parts(const int *groups, int *order, int3 *parts, int count, int group_count,
                         int size, int part_count) {
  // The last one is for numbers that do not exist.
  __shared__ int starts[MOST_GROUPS + 1];
  const auto place = [&](int row) {
    const int group = groups[row];
    return group >= 0 && group < group_count ? group : group_count;
  };
  for (int i = threadIdx.x; i <= group_count; i += blockDim.x) starts[i] = 0;
  __syncthreads();
  for (int row = threadIdx.x; row < count; row += blockDim.x) atomicAdd(&starts[place(row)], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int part = 0, start = 0;
    for (int group = 0; group <= group_count; group++) {
      const int end = start + starts[group];
      starts[group] = start;
      for (; start < end; start = min(start + size, end))
        parts[part++] = {start, min(start + size, end), group < group_count ? group : -1};
    }
    for (; part < part_count; part++) parts[part] = {0, 0, 0};
  }
  __syncthreads();
  for (int row = threadIdx.x; row < count; row += blockDim.x)
    order[atomicAdd(&starts[place(row)], 1)] = row;
}
