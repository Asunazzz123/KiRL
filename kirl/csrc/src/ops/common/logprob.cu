#include "kirl/cuda/scoring.cuh"

namespace kirl::cuda {
void forward_scalar(Forward args) { dispatch_scores<Scalar>(args); }
void backward_scalar(Backward args) { dispatch_scores<Scalar>(args); }
}  // namespace kirl::cuda
