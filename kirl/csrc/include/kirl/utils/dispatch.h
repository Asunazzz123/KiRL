#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirl::cuda {
enum class Dtype { F32, F16, BF16 };

struct Layout {
  int64_t rows;
  int64_t columns;
  int64_t rows_per_batch;
  int64_t batch_gap;
  int tiles;
  Dtype dtype;
  cudaStream_t stream;
};

constexpr int64_t ceil_div(int64_t x, int64_t divisor) {
  return x / divisor + (x % divisor != 0);
}

struct Scalar {
  static constexpr int forward_threads = 128;
  static constexpr int backward_threads = 128;
  static constexpr int tile = 1024;
  static constexpr int load_bytes = 0;  // Single element, no alignment requirement.
  static constexpr bool force_vector_store = false;
};
}  // namespace kirl::cuda
