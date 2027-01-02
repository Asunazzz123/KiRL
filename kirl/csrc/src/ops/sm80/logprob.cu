#include "kirl/arch/sm80/policy.cuh"
#include "kirl/cuda/scoring.cuh"

namespace kirl::cuda {
void forward_sm80(Forward args) { dispatch_scores<Sm80>(args); }
void backward_sm80(Backward args) { dispatch_scores<Sm80>(args); }
}  // namespace kirl::cuda
