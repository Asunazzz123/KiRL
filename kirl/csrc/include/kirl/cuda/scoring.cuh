#pragma once

#include "kirl/cuda/reduce.cuh"
#include "kirl/cuda/vectorize.cuh"
#include "kirl/ops/entropy.h"

namespace kirl::cuda {

__device__ __forceinline__ float score_exp(float x) {
#ifdef KIRL_OPS_FAST_EXP
  return __expf(x);
#else
  return expf(x);
#endif
}

// A response slice keeps the original prompt+response stride between batches.
// Actions, row statistics and output gradients stay densely indexed by row.
__device__ __forceinline__ int64_t source_offset(const Layout& shape, int64_t row) {
  const auto dense = row * shape.columns;
  if (!shape.batch_gap) return dense;
  return dense + (row / shape.rows_per_batch) * shape.batch_gap;
}

template <class T>
__device__ __forceinline__ void finalize(Forward args, int64_t row, float maximum,
                                         float mass, float moment) {
  const float log_mass = logf(mass);
  // Avoid losing the normalization term when the entire row has a large bias.
  args.row_stats[row] = maximum;
  args.row_stats[args.shape.rows + row] = log_mass;
  if (args.actions != nullptr) {
    const int64_t id = args.actions[row];
    float result = CUDART_NAN_F;
    if (id >= 0 && id < args.shape.columns) {
      const T* source = static_cast<const T*>(args.logits);
      result = (to_float(source[source_offset(args.shape, row) + id]) - maximum) - log_mass;
    }
    args.logprob[row] = result;
  }
  if (args.entropy != nullptr) args.entropy[row] = log_mass - moment / mass;
}

// Read each logit once, then keep this tile's values in registers while
// reducing. Only three floats per tile are written to temporary storage.
template <class T, class Policy, bool WithEntropy>
__global__ void score_tile(Forward args) {
  constexpr int threads = Policy::forward_threads;
  constexpr int count = Policy::tile / threads;
  using Vec = Pack<T, Policy>;
  constexpr int width = Vec::width;
  static_assert(Policy::tile % (threads * width) == 0);
  const int64_t row = blockIdx.x / args.shape.tiles;
  const auto tile = blockIdx.x % args.shape.tiles;
  const auto columns = args.shape.columns;
  const T* src = static_cast<const T*>(args.logits) + source_offset(args.shape, row);
  const int64_t start = static_cast<int64_t>(tile) * Policy::tile + threadIdx.x * width;
  float values[count];
  float local_max = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < count; i += width) {
    const int64_t col = start + i * threads;
    if (col < columns) {
      const Vec vec = Vec::load(src + col);
#pragma unroll
      for (int j = 0; j < width; ++j) {
        values[i + j] = to_float(vec.elements[j]);
        local_max = fmaxf(local_max, values[i + j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < width; ++j) values[i + j] = -CUDART_INF_F;
    }
  }
  const float maximum = block_reduce<threads, true>(local_max);
  float mass = 0.f, moment = 0.f;
#pragma unroll
  for (int i = 0; i < count; ++i) {
    // Masked vocabulary entries and padding never contribute 0 * (-inf).
    if (values[i] == -CUDART_INF_F) continue;
    const float offset = values[i] - maximum;
    const float w = score_exp(offset);
    mass += w;
    if constexpr (WithEntropy) {
      if (w > 0.f) moment = fmaf(w, offset, moment);
    }
  }
  mass = block_reduce<threads, false>(mass);
  if constexpr (WithEntropy) moment = block_reduce<threads, false>(moment);
  if (threadIdx.x == 0) {
    if (args.shape.tiles == 1) {
      finalize<T>(args, row, maximum, mass, moment);
    } else {
      float* state = args.partials + static_cast<int64_t>(blockIdx.x) * kStats;
      state[0] = maximum;
      state[1] = mass;
      state[2] = moment;
    }
  }
}

template <class T, class Policy>
__global__ void grad_tile(Backward args) {
  using Vec = Pack<T, Policy>;
  constexpr int width = Vec::width;
  constexpr int threads = Policy::backward_threads;
  static_assert(Policy::tile % (threads * width) == 0);
  const int64_t row = blockIdx.x / args.shape.tiles;
  const auto tile = blockIdx.x % args.shape.tiles;
  const auto columns = args.shape.columns;
  const auto start = static_cast<int64_t>(tile) * Policy::tile + threadIdx.x * width;
  const T* src = static_cast<const T*>(args.logits) + source_offset(args.shape, row);
  T* dst = static_cast<T*>(args.grad_logits) + row * columns;
  const float maximum = args.row_stats[row];
  const float log_mass = args.row_stats[args.shape.rows + row];
  const float dlogp = args.grad_logprob ? args.grad_logprob[row] : 0.f;
  const float dh = args.grad_entropy ? args.grad_entropy[row] : 0.f;
  const float h = args.entropy ? args.entropy[row] : 0.f;
  const int64_t target = args.actions ? args.actions[row] : -1;
#pragma unroll
  for (int i = 0; i < Policy::tile; i += threads * width) {
    const int64_t col = start + i;
    if (col >= columns) continue;
    const Vec vec = Vec::load(src + col);
    Vec grad;
#pragma unroll
    for (int j = 0; j < width; ++j) {
      const float lp = (to_float(vec.elements[j]) - maximum) - log_mass;
      const float p = score_exp(lp);
      float g = dlogp * (static_cast<float>(col + j == target) - p);
      if (args.grad_entropy && p != 0.f) g -= dh * p * (lp + h);
      grad.elements[j] = from_float<T>(g);
    }
    grad.store(dst + col);
  }
}

template <class Policy, class T>
inline void score_launch(Forward args) {
  const auto grid = args.shape.rows * args.shape.tiles;
  if (args.entropy) {
    score_tile<T, Policy, true><<<grid, Policy::forward_threads, 0, args.shape.stream>>>(args);
  } else {
    score_tile<T, Policy, false><<<grid, Policy::forward_threads, 0, args.shape.stream>>>(args);
  }
}

template <class Policy, class T>
inline void score_launch(Backward args) {
  const auto grid = args.shape.rows * args.shape.tiles;
  grad_tile<T, Policy><<<grid, Policy::backward_threads, 0, args.shape.stream>>>(args);
}

template <class Policy, class Args>
inline void dispatch_scores(Args args) {
  switch (args.shape.dtype) {
    case Dtype::F32: return score_launch<Policy, float>(args);
    case Dtype::F16: return score_launch<Policy, __half>(args);
    case Dtype::BF16: return score_launch<Policy, __nv_bfloat16>(args);
  }
}
}  // namespace kirl::cuda
