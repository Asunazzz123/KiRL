#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

namespace kirl {
inline void check_dense(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda() && tensor.layout() == at::kStrided && tensor.is_contiguous(),
              name, " must be a contiguous CUDA tensor");
}

inline void check_like(const at::Tensor& tensor, const at::Tensor& source, at::ScalarType dtype,
                       at::IntArrayRef shape, const char* name) {
  check_dense(tensor, name);
  TORCH_CHECK(tensor.device() == source.device(), name, " must be on ", source.device());
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " must have dtype ", dtype);
  TORCH_CHECK(tensor.sizes() == shape, name, " must have shape ", shape);
}
}  // namespace kirl
