#include <torch/library.h>

#include "kirl/ops/gae.h"
#include "kirl/ops/logprob.h"

TORCH_LIBRARY(kirl, m) {
  m.def("logprob_entropy(Tensor logits, Tensor? actions, bool with_entropy) -> "
        "(Tensor logprob, Tensor entropy, Tensor row_stats)");
  m.def("logprob_entropy_backward(Tensor logits, Tensor? actions, Tensor row_stats, Tensor entropy, "
        "Tensor? grad_logprob, Tensor? grad_entropy) -> Tensor");
  m.def("gae(Tensor rewards, Tensor values, Tensor mask, float gamma, float gae_lambda) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(kirl, CUDA, m) {
  m.impl("logprob_entropy", TORCH_FN(kirl::logprob_entropy));
  m.impl("logprob_entropy_backward", TORCH_FN(kirl::logprob_entropy_backward));
  m.impl("gae", TORCH_FN(kirl::gae));
}
