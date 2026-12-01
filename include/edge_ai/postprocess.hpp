#pragma once

#include <edge_ai/preprocess.hpp>
#include <edge_ai/decoded_candidate.hpp>
#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>

namespace edge_ai
{

struct Detection
{
    int class_id{-1};
    float confidence{0.0F};
    cv::Rect2f box;
};

// CPU Decode + NMS + 坐标还原
std::vector<Detection> postprocess_yolo(const float *output_data, std::size_t num_candidates,
                                        const PreprocessResult &preprocess,
                                        float confidence_threshold, float nms_iou_threshold);

// GPU Decode 后的候选框处理
std::vector<Detection> postprocess_decoded(std::vector<CudaCandidate> candidates,
                                           const PreprocessResult &preprocess,
                                           float nms_iou_threshold);

} // namespace edge_ai