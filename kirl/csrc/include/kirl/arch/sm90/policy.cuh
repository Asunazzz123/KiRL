#pragma once

namespace kirl::cuda {
// Wider tiles halve the number of partial statistics for large vocabularies.
struct Sm90 {
  static constexpr int forward_threads = 512;
  static constexpr int backward_threads = 512;
  static constexpr int min_columns = 2048;
  static constexpr int tile = 8192;
  static constexpr int load_bytes = 16;
  static constexpr bool force_vector_store = false;
};
}  // namespace kirl::cuda
