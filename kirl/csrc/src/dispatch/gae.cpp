#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>

#include "kirl/ops/gae.h"
#include "kirl/utils/check.h"

namespace kirl {
std::tuple<at::Tensor, at::Tensor> gae(const at::Tensor& rewards, const at::Tensor& values,
                                      const at::Tensor& mask, double gamma, double gae_lambda) {
  check_dense(rewards, "rewards");
  TORCH_CHECK(rewards.dim() == 2 && rewards.scalar_type() == at::kFloat, "expected FP32 rewards [B,T]");
  check_like(values, rewards, at::kFloat, rewards.sizes(), "values");
  check_like(mask, rewards, at::kBool, rewards.sizes(), "mask");
  TORCH_CHECK(gamma >= 0 && gamma <= 1 && gae_lambda >= 0 && gae_lambda <= 1,
              "gamma and gae_lambda must be in [0,1]");
  const c10::cuda::CUDAGuard guard(rewards.device());
  auto advantages = at::empty(rewards.sizes(), rewards.options());
  auto returns = at::empty(rewards.sizes(), rewards.options());
  if (rewards.numel() > 0) {
    TORCH_CHECK(rewards.size(0) <= std::numeric_limits<int>::max(), "batch too large for CUDA grid");
    cuda::launch_gae(
        rewards.data_ptr<float>(), values.data_ptr<float>(), mask.data_ptr<bool>(),
        static_cast<float>(gamma), static_cast<float>(gamma * gae_lambda),
        rewards.size(0), rewards.size(1), advantages.data_ptr<float>(), returns.data_ptr<float>(),
        c10::cuda::getCurrentCUDAStream(rewards.get_device()).stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {advantages, returns};
}
}  // namespace kirl
