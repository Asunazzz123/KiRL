#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>

#include "kirl/arch/sm80/policy.cuh"
#include "kirl/arch/sm90/policy.cuh"
#include "kirl/ops/entropy.h"
#include "kirl/utils/check.h"

namespace kirl {
namespace {
struct Plan {
  cuda::Layout layout;
  void (*forward)(cuda::Forward);
  void (*backward)(cuda::Backward);
};

cuda::Dtype checked_dtype(at::ScalarType type) {
  switch (type) {
    case at::kFloat: return cuda::Dtype::F32;
    case at::kHalf: return cuda::Dtype::F16;
    case at::kBFloat16: return cuda::Dtype::BF16;
    default: TORCH_CHECK(false, "logits must be float32, float16, or bfloat16");
  }
}

void check_logits(const at::Tensor& logits) {
  TORCH_CHECK(logits.is_cuda() && logits.layout() == at::kStrided, "expected strided CUDA logits");
  TORCH_CHECK((logits.dim() == 2 || logits.dim() == 3) && logits.size(-1) > 0,
              "expected logits [N,V] or [B,T,V] with V > 0");
  if (logits.dim() == 2) {
    TORCH_CHECK(logits.is_contiguous(), "2D logits must be contiguous");
  } else {
    TORCH_CHECK(logits.stride(2) == 1 && logits.stride(1) == logits.size(2) && logits.stride(0) >= 0,
                "3D logits must have strides [batch_stride,V,1]");
    TORCH_CHECK(logits.size(0) <= 1 || logits.stride(0) >= logits.numel() / logits.size(0),
                "3D logits must have non-overlapping batches");
  }
}

Plan make_plan(const at::Tensor& logits, const OptionalTensor& actions) {
  const auto columns = logits.size(-1);
  const auto rows = logits.numel() / columns;
  const auto rows_per_batch = logits.size(-2);
  const auto batch_gap = logits.dim() == 3 && logits.size(0) > 1
                             ? logits.stride(0) - rows_per_batch * columns
                             : 0;
  const auto dtype = checked_dtype(logits.scalar_type());
  if (actions) check_like(*actions, logits, at::kLong, {rows}, "actions");

  int major;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, logits.get_device()));
  const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  // A contiguous view can still start at a nonzero offset. Every vector
  // load (including the last pack in every row) must be naturally aligned.
  const auto pack = 16 / logits.element_size();
  const bool aligned = reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0 &&
                       columns % pack == 0 && batch_gap % pack == 0;
  Plan plan{{rows, columns, rows_per_batch, batch_gap, 0, dtype, stream},
            cuda::forward_scalar, cuda::backward_scalar};
  int width = cuda::Scalar::tile;
  if (aligned && major >= 9 && columns >= cuda::Sm90::min_columns) {
    width = cuda::Sm90::tile;
    plan.forward = cuda::forward_sm90;
    plan.backward = cuda::backward_sm90;
  } else if (aligned && major >= 8 && columns >= cuda::Sm80::min_columns) {
    width = cuda::Sm80::tile;
    plan.forward = cuda::forward_sm80;
    plan.backward = cuda::backward_sm80;
  }
  const auto tiles = cuda::ceil_div(columns, width);
  constexpr auto limit = std::numeric_limits<int>::max();
  TORCH_CHECK(tiles <= limit && rows <= limit / tiles, "input too large for CUDA grid");
  plan.layout.tiles = static_cast<int>(tiles);
  return plan;
}
}  // namespace

ScoreResult logprob_entropy(const at::Tensor& logits, const OptionalTensor& actions, bool with_entropy) {
  check_logits(logits);
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto plan = make_plan(logits, actions);
  const auto n = plan.layout.rows;
  const auto opts = logits.options().dtype(at::kFloat);
  auto prob = at::empty({actions ? n : 0}, opts);
  auto entropy = at::empty({with_entropy ? n : 0}, opts);
  auto row_stats = at::empty({2, n}, opts);
  if (n != 0) {
    const auto tiles = plan.layout.tiles;
    // A single tile writes the final output directly and needs no workspace.
    at::Tensor partials;
    if (tiles > 1) partials = at::empty({n, tiles, cuda::kStats}, opts);
    cuda::Forward args{
        plan.layout, logits.data_ptr(), actions ? actions->data_ptr<int64_t>() : nullptr,
        actions ? prob.data_ptr<float>() : nullptr, with_entropy ? entropy.data_ptr<float>() : nullptr,
        row_stats.data_ptr<float>(), tiles > 1 ? partials.data_ptr<float>() : nullptr};
    plan.forward(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (tiles > 1) {
      cuda::merge_tiles(args);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  return {prob, entropy, row_stats};
}

at::Tensor logprob_entropy_backward(
    const at::Tensor& logits, const OptionalTensor& actions, const at::Tensor& row_stats,
    const at::Tensor& entropy, const OptionalTensor& grad_logprob, const OptionalTensor& grad_entropy) {
  check_logits(logits);
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto plan = make_plan(logits, actions);
  const auto n = plan.layout.rows;
  check_like(row_stats, logits, at::kFloat, {2, n}, "row_stats");
  check_like(entropy, logits, at::kFloat, {grad_entropy || entropy.numel() ? n : 0}, "entropy");
  if (grad_logprob) {
    TORCH_CHECK(actions.has_value(), "actions required for logprob gradient");
    check_like(*grad_logprob, logits, at::kFloat, {n}, "grad_logprob");
  }
  if (grad_entropy) check_like(*grad_entropy, logits, at::kFloat, {n}, "grad_entropy");
  auto grad = at::empty(logits.sizes(), logits.options());
  if (n != 0) {
    cuda::Backward args{
        plan.layout, logits.data_ptr(), actions ? actions->data_ptr<int64_t>() : nullptr,
        row_stats.data_ptr<float>(), grad_entropy ? entropy.data_ptr<float>() : nullptr,
        grad_logprob ? grad_logprob->data_ptr<float>() : nullptr,
        grad_entropy ? grad_entropy->data_ptr<float>() : nullptr, grad.data_ptr()};
    plan.backward(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return grad;
}
}  // namespace kirl
