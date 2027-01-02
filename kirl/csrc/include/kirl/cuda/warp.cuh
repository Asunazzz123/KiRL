#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

namespace kirl::cuda {
inline constexpr int kWarpSize = 32;
inline constexpr unsigned kFullWarp = 0xffffffffu;

template <bool Max>
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
  for (int stride = kWarpSize / 2; stride; stride /= 2) {
    float rhs = __shfl_down_sync(kFullWarp, v, stride);
    v = Max ? fmaxf(v, rhs) : v + rhs;
  }
  return v;
}
}  // namespace kirl::cuda
