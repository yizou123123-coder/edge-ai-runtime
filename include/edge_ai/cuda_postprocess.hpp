#pragma once

#include <edge_ai/decoded_candidate.hpp>
#include <cuda_runtime_api.h>

namespace edge_ai
{

// CUDA 后处理 Host Wrapper
void cuda_postprocess_launch(const float *output, int num_candidates, float confidence_threshold,
                             CudaCandidate *candidates, int *candidate_count, cudaStream_t stream);
} // namespace edge_ai