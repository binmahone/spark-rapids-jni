/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cudf_jni_apis.hpp"

#include <cudf/io/config_utils.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <bit>
#include <cstddef>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include "range_window.hpp"
#include "host_range_inputs.hpp"
#include <kvikio/threadpool_wrapper.hpp>
#include <kvikio/host_read_ranges.hpp>
#include <kvikio/defaults.hpp>
#include <kvikio/detail/posix_io.hpp>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <exception>
#include <future>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

std::atomic<uint64_t> read_calls{0}, bounded_calls{0}, limited_calls{0};
std::atomic<uint64_t> read_ranges_count{0}, read_bytes{0}, max_ranges{0};
std::atomic<uint64_t> peak_outstanding{0}, read_wall_ns{0}, read_failures{0}, max_range_bytes{0};

void update_max(std::atomic<uint64_t>& value, uint64_t candidate)
{
  auto current = value.load(std::memory_order_relaxed);
  while (current < candidate &&
         !value.compare_exchange_weak(current, candidate, std::memory_order_relaxed)) {}
}

std::size_t configured_window()
{
  static std::size_t const value = [] {
    auto const* text = std::getenv("RAPIDS_DIAGNOSTIC_NATIVE_RANGE_WINDOW");
    if (text == nullptr || std::string(text) == "0") return std::size_t{0};
    if (std::string(text) == "4") return std::size_t{4};
    throw std::invalid_argument("RAPIDS_DIAGNOSTIC_NATIVE_RANGE_WINDOW must be 0 or 4");
  }();
  return value;
}

std::atomic<uint64_t> pool_work_items{0};
int reader_mode()
{
  static int const mode = [] {
    auto const* text = std::getenv("RAPIDS_DIAGNOSTIC_NATIVE_READER_MODE");
    std::string const value = text == nullptr ? "datasource" : text;
    if (value == "datasource") return 0;
    if (value == "direct-per-range") return 1;
    if (value == "strided-four") return 2;
    if (value == "host-range-api") return 3;
    throw std::invalid_argument("Unknown diagnostic native reader mode");
  }();
  return mode;
}

struct NativeSource {
  std::unique_ptr<cudf::io::datasource> source;
  std::unique_ptr<kvikio::FileHandle> host_file;
};

cudf::io::datasource* as_source(jlong j_handle)
{
  return std::bit_cast<NativeSource*>(j_handle)->source.get();
}

/**
 * Start `read_async(file_offset, length, dst)` for every non-empty range, wait for all of them and
 * rethrow the first failure. Each started read must finish before returning, since it writes into
 * the caller's buffer.
 */
template <typename ReadAsync>
void read_ranges(JNIEnv* env,
                 cudf::io::datasource const& source,
                 jlongArray j_file_offsets,
                 jlongArray j_lengths,
                 jlongArray j_dst_addresses,
                 ReadAsync read_async, kvikio::FileHandle* host_file = nullptr)
{
  // Views of the Java arrays; the Java side has already checked each range fits the destination.
  cudf::jni::native_jlongArray const file_offsets(env, j_file_offsets);
  cudf::jni::native_jlongArray const lengths(env, j_lengths);
  cudf::jni::native_jlongArray const dst_addresses(env, j_dst_addresses);
  CUDF_EXPECTS(file_offsets.size() == lengths.size() && dst_addresses.size() == lengths.size(),
               "range arrays must have the same length");

  // Validate every range before starting any read, so a bad range fails the call without writing
  // to the destination. The length check is written as a subtraction so it cannot overflow.
  auto const inputs = range_diagnostic::snapshot_range_inputs(file_offsets, lengths, dst_addresses);
  auto const file_size = source.size();
  for (int i = 0; i < lengths.size(); ++i) {
    CUDF_EXPECTS(inputs.offsets[i] >= 0 && inputs.lengths[i] >= 0 &&
                   static_cast<std::size_t>(inputs.offsets[i]) <= file_size &&
                   static_cast<std::size_t>(inputs.lengths[i]) <=
                     file_size - static_cast<std::size_t>(inputs.offsets[i]),
                 "read range is outside the file");
  }

  std::vector<std::size_t> requested;
  requested.reserve(lengths.size());
  std::size_t count = 0;
  for (int i = 0; i < lengths.size(); ++i) {
    requested.push_back(static_cast<std::size_t>(inputs.lengths[i]));
    if (inputs.lengths[i] > 0) ++count;
    update_max(max_range_bytes, requested.back());
  }
  auto const window = configured_window();
  ++read_calls;
  if (window != 0) ++bounded_calls;
  if (window != 0 && count > window) ++limited_calls;
  update_max(max_ranges, count);
  range_diagnostic::WindowStats stats;
  auto const start = std::chrono::steady_clock::now();
  auto record = [&] {
    read_ranges_count.fetch_add(count, std::memory_order_relaxed);
    pool_work_items.fetch_add(stats.submitted, std::memory_order_relaxed);
    read_bytes.fetch_add(stats.bytes, std::memory_order_relaxed);
    update_max(peak_outstanding, stats.peak_outstanding);
    read_wall_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count(), std::memory_order_relaxed);
  };
  try {
    auto mode = reader_mode();
    if (mode == 0) {
      range_diagnostic::read_windowed(requested, [&](std::size_t i) {
        return read_async(static_cast<std::size_t>(inputs.offsets[i]), requested[i],
                          std::bit_cast<uint8_t*>(inputs.destinations[i]));
      }, window, stats);
    } else {
      CUDF_EXPECTS(host_file != nullptr, "Host range modes require a host file");
      auto& pool = kvikio::defaults::thread_pool();
      CUDF_EXPECTS(pool.get_thread_count() == kvikio::defaults::thread_pool_nthreads(),
                   "KvikIO pool/header thread count mismatch");
      auto read_one = [&](std::size_t i) {
        return kvikio::detail::posix_host_read<kvikio::detail::PartialIO::YES>(
          host_file->fd(false), std::bit_cast<void*>(inputs.destinations[i]), requested[i],
          static_cast<std::size_t>(inputs.offsets[i]), -1);
      };
      if (mode == 3) {
        std::vector<kvikio::HostReadRange> batch;
        batch.reserve(requested.size());
        for (std::size_t i = 0; i < requested.size(); ++i) {
          batch.push_back({std::bit_cast<void*>(inputs.destinations[i]), requested[i],
                           static_cast<std::size_t>(inputs.offsets[i])});
        }
        auto const result = kvikio::read_host_ranges(*host_file, batch, 4, pool);
        stats.submitted = result.submitted_tasks;
        stats.peak_outstanding = result.submitted_tasks;
        stats.bytes = result.bytes_read;
      } else if (mode == 1) {
        range_diagnostic::read_windowed(requested, [&](std::size_t i) {
          return pool.submit_task([&, i] { return read_one(i); });
        }, 0, stats);
      } else {
        range_diagnostic::read_strided(requested, [&](auto work) {
          return pool.submit_task(std::move(work));
        }, read_one, 4, stats);
      }
    }
    record();
  } catch (...) {
    ++read_failures;
    record();
    throw;
  }
}

}  // namespace

extern "C" {

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_benchmark_NativeRangeMetrics_snapshotNative(JNIEnv* env, jclass)
{
  JNI_TRY
  {
    auto const api_counts = kvikio::host_read_batch_counters();
    jlong const values[] = {static_cast<jlong>(configured_window()),
      static_cast<jlong>(read_calls.load()), static_cast<jlong>(bounded_calls.load()),
      static_cast<jlong>(limited_calls.load()), static_cast<jlong>(read_ranges_count.load()),
      static_cast<jlong>(read_bytes.load()), static_cast<jlong>(max_ranges.load()),
      static_cast<jlong>(peak_outstanding.load()), static_cast<jlong>(read_wall_ns.load()),
      static_cast<jlong>(read_failures.load()), static_cast<jlong>(max_range_bytes.load()),
      static_cast<jlong>(reader_mode()), static_cast<jlong>(pool_work_items.load()),
      static_cast<jlong>(api_counts.calls), static_cast<jlong>(api_counts.completed),
      static_cast<jlong>(api_counts.submitted_tasks), static_cast<jlong>(api_counts.completed_bytes)};
    jlongArray result = env->NewLongArray(17);
    if (result != nullptr) env->SetLongArrayRegion(result, 0, 17, values);
    return result;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_NativeFileSource_setUpKvikioNative(
  JNIEnv* env, jclass, jint j_mode, jint j_num_threads)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::io::kvikio_integration::set_up_kvikio(
      static_cast<uint32_t>(j_num_threads),
      static_cast<cudf::io::kvikio_integration::compat_mode>(j_mode));
  }
  JNI_CATCH(env, );
}
JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_NativeFileSource_openNative(JNIEnv* env,
                                                                                     jclass,
                                                                                     jstring j_path)
{
  JNI_NULL_CHECK(env, j_path, "path is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::native_jstring path(env, j_path);
    auto owned = std::make_unique<NativeSource>();
    owned->source = cudf::io::datasource::create(std::string{path.get()});
    owned->host_file = std::make_unique<kvikio::FileHandle>(
      std::string{path.get()}, "r", kvikio::FileHandle::m644, kvikio::CompatMode::ON);
    return std::bit_cast<jlong>(owned.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_NativeFileSource_size(JNIEnv* env,
                                                                               jclass,
                                                                               jlong j_handle)
{
  JNI_NULL_CHECK(env, j_handle, "file source is null", 0);
  JNI_TRY { return static_cast<jlong>(as_source(j_handle)->size()); }
  JNI_CATCH(env, 0);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_NativeFileSource_isDeviceReadDirect(
  JNIEnv* env, jclass, jlong j_handle, jlong j_size)
{
  JNI_NULL_CHECK(env, j_handle, "file source is null", false);
  JNI_TRY
  {
    CUDF_EXPECTS(j_size >= 0, "read size must not be negative");
    return as_source(j_handle)->is_device_read_direct(static_cast<std::size_t>(j_size));
  }
  JNI_CATCH(env, false);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeFileSource_readToHost(JNIEnv* env,
                                                             jclass,
                                                             jlong j_handle,
                                                             jlongArray j_file_offsets,
                                                             jlongArray j_lengths,
                                                             jlongArray j_dst_addresses)
{
  JNI_NULL_CHECK(env, j_handle, "file source is null", );
  JNI_NULL_CHECK(env, j_file_offsets, "file offsets are null", );
  JNI_NULL_CHECK(env, j_lengths, "lengths are null", );
  JNI_NULL_CHECK(env, j_dst_addresses, "destination addresses are null", );
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto* const source = as_source(j_handle);
    read_ranges(env,
                *source,
                j_file_offsets,
                j_lengths,
                j_dst_addresses,
                [source](std::size_t file_offset, std::size_t length, uint8_t* dst) {
                  return source->host_read_async(file_offset, length, dst);
                }, std::bit_cast<NativeSource*>(j_handle)->host_file.get());
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeFileSource_readToDevice(JNIEnv* env,
                                                               jclass,
                                                               jlong j_handle,
                                                               jlongArray j_file_offsets,
                                                               jlongArray j_lengths,
                                                               jlongArray j_dst_addresses,
                                                               jlong j_stream)
{
  JNI_NULL_CHECK(env, j_handle, "file source is null", );
  JNI_NULL_CHECK(env, j_file_offsets, "file offsets are null", );
  JNI_NULL_CHECK(env, j_lengths, "lengths are null", );
  JNI_NULL_CHECK(env, j_dst_addresses, "destination addresses are null", );
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto* const source = as_source(j_handle);
    CUDF_EXPECTS(source->supports_device_read(), "file source does not support device reads");
    cuda::stream_ref const stream{reinterpret_cast<cudaStream_t>(j_stream)};
    read_ranges(env,
                *source,
                j_file_offsets,
                j_lengths,
                j_dst_addresses,
                [source, stream](std::size_t file_offset, std::size_t length, uint8_t* dst) {
                  return source->device_read_async(file_offset, length, dst, stream);
                });
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_NativeFileSource_close(JNIEnv* env,
                                                                               jclass,
                                                                               jlong j_handle)
{
  JNI_TRY { cudf::jni::safe_delete<NativeSource>(j_handle); }
  JNI_CATCH(env, );
}
}  // extern "C"
