/* Copyright (c) 2026, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0. */
#pragma once
#include <cstdint>
#include <vector>

namespace range_diagnostic {
struct RangeInputs {
  std::vector<int64_t> offsets;
  std::vector<int64_t> lengths;
  std::vector<int64_t> destinations;
};

// JNI array access and release belong to the calling Java thread.
// Worker tasks read only these owned native vectors and finish before they are destroyed.
template <typename Array>
RangeInputs snapshot_range_inputs(Array const& offsets, Array const& lengths,
                                 Array const& destinations)
{
  return {offsets.template to_vector<int64_t>(), lengths.template to_vector<int64_t>(),
          destinations.template to_vector<int64_t>()};
}
}  // namespace range_diagnostic
