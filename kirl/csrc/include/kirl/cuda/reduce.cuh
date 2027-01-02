#pragma once

#include "kirl/cuda/warp.cuh"

namespace kirl::cuda {
// Broadcast the result to the whole CTA; multiple reductions reuse shared
// scratch only after everyone has read the last result.
template <int Threads, bool Max>
__device__ __forceinline__ float block_reduce(float value) {
  static_assert(Threads % kWarpSize == 0 && Threads <= 1024);
  constexpr int warps = Threads / kWarpSize;
  __shared__ float scratch[warps];
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  value = warp_reduce<Max>(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    const float init = Max ? -CUDART_INF_F : 0.f;
    value = warp_reduce<Max>(lane < warps ? scratch[lane] : init);
    if (lane == 0) scratch[0] = value;
  }
  __syncthreads();
  value = scratch[0];
  __syncthreads();
  return value;
}
}  // namespace kirl::cuda
