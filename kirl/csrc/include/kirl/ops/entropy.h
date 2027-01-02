#pragma once

#include "kirl/ops/logprob.h"

namespace kirl::cuda {
// State of one vocabulary tile: max x, sum exp(x-max), sum exp(x-max)*(x-max).
// The last field is not used by logprob-only calls.
inline constexpr int kStats = 3;
void merge_tiles(Forward args);
}  // namespace kirl::cuda
