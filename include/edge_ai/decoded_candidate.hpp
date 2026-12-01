#pragma once

namespace edge_ai
{

struct CudaCandidate
{
    float cx = 0.0F;
    float cy = 0.0F;
    float w = 0.0F;
    float h = 0.0F;

    float score = 0.0F;

    int class_id = -1;
    int candidate_id = -1;
};

} // namespace edge_ai