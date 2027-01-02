#include "kirl/cuda/scoring.cuh"

namespace kirl::cuda {
namespace {
constexpr int kThreads = 128;

template <class T>
__global__ void merge_kernel(Forward args) {
  const int64_t row = blockIdx.x;
  const int64_t tiles = args.shape.tiles;
  const float* stats = args.partials + row * tiles * kStats;
  float maximum = -CUDART_INF_F;
  for (int64_t i = threadIdx.x; i < tiles; i += kThreads) {
    maximum = fmaxf(maximum, stats[kStats * i]);
  }
  maximum = block_reduce<kThreads, true>(maximum);
  float mass = 0.f, moment = 0.f;
  for (int64_t i = threadIdx.x; i < tiles; i += kThreads) {
    const float* tile = stats + kStats * i;
    if (tile[1] == 0.f) continue;
    const float delta = tile[0] - maximum;
    const float scale = expf(delta);
    mass = fmaf(scale, tile[1], mass);
    if (args.entropy && scale > 0.f) {
      // Shift each local first moment to the global maximum before adding.
      moment = fmaf(scale, fmaf(delta, tile[1], tile[2]), moment);
    }
  }
  mass = block_reduce<kThreads, false>(mass);
  if (args.entropy) moment = block_reduce<kThreads, false>(moment);
  if (threadIdx.x == 0) finalize<T>(args, row, maximum, mass, moment);
}
}  // namespace

void merge_tiles(Forward args) {
  const auto grid = args.shape.rows;
  const auto stream = args.shape.stream;
  switch (args.shape.dtype) {
    case Dtype::F32: merge_kernel<float><<<grid, kThreads, 0, stream>>>(args); break;
    case Dtype::F16: merge_kernel<__half><<<grid, kThreads, 0, stream>>>(args); break;
    case Dtype::BF16: merge_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(args); break;
  }
}
}  // namespace kirl::cuda
