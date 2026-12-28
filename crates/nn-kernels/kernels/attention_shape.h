#pragma once
#include "gpu.h"

// The same layout as `AttentionShape` in the backend.
struct AttentionShape {
  int64 mask_batch, mask_head;  // strides of the mask, which may be 0
  int64 key_batch, key_head;    // strides of the keys and values
  int heads, key_heads, length, key_length, dim, causal;
  float scale;
};
