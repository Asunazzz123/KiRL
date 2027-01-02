#pragma once

#include "kirl/utils/dispatch.h"

namespace kirl::cuda {
struct Forward {
  Layout shape;
  const void* logits;
  const int64_t* actions;
  float* logprob;
  float* entropy;
  float* row_stats;  // [2, rows]: maximum, log of the centered exponential sum.
  float* partials;
};

struct Backward {
  Layout shape;
  const void* logits;
  const int64_t* actions;
  const float* row_stats;
  const float* entropy;
  const float* grad_logprob;
  const float* grad_entropy;
  void* grad_logits;
};

void forward_scalar(Forward args);
void backward_scalar(Backward args);
void forward_sm80(Forward args);
void backward_sm80(Backward args);
void forward_sm90(Forward args);
void backward_sm90(Backward args);
}  // namespace kirl::cuda

#ifndef __CUDACC__
#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>
namespace kirl {
using OptionalTensor = std::optional<at::Tensor>;
using ScoreResult = std::tuple<at::Tensor, at::Tensor, at::Tensor>;
ScoreResult logprob_entropy(const at::Tensor& logits, const OptionalTensor& actions, bool with_entropy);
at::Tensor logprob_entropy_backward(
    const at::Tensor& logits, const OptionalTensor& actions, const at::Tensor& row_stats,
    const at::Tensor& entropy, const OptionalTensor& grad_logprob, const OptionalTensor& grad_entropy);
}  // namespace kirl
#endif
