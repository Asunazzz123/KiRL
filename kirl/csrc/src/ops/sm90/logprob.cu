#include "kirl/arch/sm90/policy.cuh"
#include "kirl/cuda/scoring.cuh"

namespace kirl::cuda {
void forward_sm90(Forward args) { dispatch_scores<Sm90>(args); }
void backward_sm90(Backward args) { dispatch_scores<Sm90>(args); }
}  // namespace kirl::cuda
