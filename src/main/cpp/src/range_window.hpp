/* Copyright (c) 2026, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0. */
#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace range_diagnostic {
struct WindowStats {
  std::size_t submitted = 0;
  std::size_t bytes = 0;
  std::size_t peak_outstanding = 0;
};

// A completed future occupies its window slot until its result has been consumed.
// All started reads are drained before either successful return or failure propagation.
template <typename StartRead>
void read_windowed(std::vector<std::size_t> const& lengths,
                   StartRead start_read,
                   std::size_t window,
                   WindowStats& stats)
{
  std::vector<std::pair<std::future<std::size_t>, std::size_t>> reads;
  reads.reserve(lengths.size());
  std::size_t consumed = 0;
  std::exception_ptr error;
  auto consume = [&] {
    auto& [future, expected] = reads[consumed++];
    try {
      if (future.get() != expected && !error) {
        error = std::make_exception_ptr(std::runtime_error("short read"));
      }
    } catch (...) {
      if (!error) error = std::current_exception();
    }
  };
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    if (lengths[i] == 0) continue;
    if (window != 0 && reads.size() - consumed >= window) {
      consume();
      if (error) break;
    }
    try {
      reads.emplace_back(start_read(i), lengths[i]);
      ++stats.submitted;
      stats.bytes += lengths[i];
      stats.peak_outstanding = std::max(stats.peak_outstanding, reads.size() - consumed);
    } catch (...) {
      if (!error) error = std::current_exception();
      break;
    }
  }
  while (consumed < reads.size()) consume();
  if (error) std::rethrow_exception(error);
}
// Each lane is a single pool task; its synchronous reads never submit nested pool work.
template <typename Submit, typename ReadSync>
void read_strided(std::vector<std::size_t> const& lengths, Submit submit,
                  ReadSync read_sync, std::size_t lanes, WindowStats& stats)
{
  if (lanes == 0) throw std::invalid_argument("Lane count must be positive");
  auto const tasks = std::min(lanes, lengths.size());
  if (tasks == 0) return;
  std::vector<std::size_t> totals(tasks, 0);
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    if (std::numeric_limits<std::size_t>::max() - totals[i % tasks] < lengths[i]) {
      throw std::invalid_argument("Lane byte count overflow");
    }
    totals[i % tasks] += lengths[i];
  }
  read_windowed(totals, [&](std::size_t lane) {
    return submit([&, lane] {
      std::size_t result = 0;
      for (std::size_t i = lane; i < lengths.size(); i += tasks) {
        if (lengths[i] == 0) continue;
        auto const count = read_sync(i);
        if (count != lengths[i]) throw std::runtime_error("short read");
        result += count;
      }
      return result;
    });
  }, 0, stats);
}
}  // namespace range_diagnostic
