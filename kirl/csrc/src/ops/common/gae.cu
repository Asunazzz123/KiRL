#include "kirl/cuda/warp.cuh"
#include "kirl/ops/gae.h"

namespace kirl::cuda {
namespace {
// One warp scans a trajectory, composing suffixes of f_t(a) = delta_t + decay*a.
// A masked sample is the constant zero map and breaks both bootstrap and carry.
__global__ void gae_kernel(const float* rewards, const float* values, const bool* mask,
                           float gamma, float decay, int64_t steps, float* advantages, float* returns) {
  const int lane = threadIdx.x;
  const int64_t row = blockIdx.x * steps;
  float carry = 0.f;
  for (int64_t end = steps; end > 0; end -= kWarpSize) {
    const int64_t t = end - kWarpSize + lane;
    const auto i = row + t;
    const bool active = t >= 0 && mask[i];
    const float v = active ? values[i] : 0.f;
    const float next = active && t + 1 < steps && mask[i + 1] ? values[i + 1] : 0.f;
    float delta = active ? rewards[i] + gamma * next - v : 0.f;
    float scale = active ? decay : 0.f;
#pragma unroll
    for (int stride = 1; stride < kWarpSize; stride *= 2) {
      const float rhs = __shfl_down_sync(kFullWarp, delta, stride);
      const float factor = __shfl_down_sync(kFullWarp, scale, stride);
      if (lane + stride < kWarpSize && scale != 0.f) {
        delta = fmaf(scale, rhs, delta);
        scale *= factor;
      }
    }
    const float adv = scale == 0.f ? delta : fmaf(scale, carry, delta);
    carry = __shfl_sync(kFullWarp, adv, 0);
    if (t >= 0) {
      advantages[i] = adv;
      returns[i] = adv + v;
    }
  }
}
}  // namespace

void launch_gae(const float* rewards, const float* values, const bool* mask, float gamma,
                float decay, int64_t batch, int64_t steps, float* advantages,
                float* returns, cudaStream_t stream) {
  gae_kernel<<<batch, kWarpSize, 0, stream>>>(rewards, values, mask, gamma, decay, steps, advantages, returns);
}
}  // namespace kirl::cuda
