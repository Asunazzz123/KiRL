#pragma once

#include "kirl/utils/dispatch.h"

namespace kirl::cuda {
void launch_gae(const float* rewards, const float* values, const bool* mask, float gamma,
                float decay, int64_t batch, int64_t steps, float* advantages,
                float* returns, cudaStream_t stream);
}  // namespace kirl::cuda

#ifndef __CUDACC__
#include <ATen/core/Tensor.h>
#include <tuple>
namespace kirl {
std::tuple<at::Tensor, at::Tensor> gae(const at::Tensor& rewards, const at::Tensor& values,
                                      const at::Tensor& mask, double gamma, double gae_lambda);
}  // namespace kirl
#endif
