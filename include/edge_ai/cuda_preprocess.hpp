#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace edge_ai
{

void cuda_preprocess_launch(const std::uint8_t *src, float *dst, int src_w, int src_h,
                            int resized_w, int resized_h, int pad_x, int pad_y,
                            cudaStream_t stream);

}
