#pragma once

namespace kirl::cuda {
// Four warps per block, 32 logits per thread for the A800 scoring kernels.
struct Sm80 {
  static constexpr int forward_threads = 128;
  static constexpr int backward_threads = 128;
  static constexpr int min_columns = 1024;
  static constexpr int tile = 4096;
  static constexpr int load_bytes = 16;
  static constexpr bool force_vector_store = true;
};
}  // namespace kirl::cuda
