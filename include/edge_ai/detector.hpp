#pragma once

#include <edge_ai/postprocess.hpp>
#include <edge_ai/preprocess.hpp>
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <edge_ai/inference_engine.hpp>

#include <memory>
#include <string>
#include <vector>

namespace edge_ai
{

struct DetectionTiming
{
    double preprocess_ms{0.0};
    double inference_ms{0.0};
    double postprocess_ms{0.0};
};

class OnnxDetector
{
  public:
    explicit OnnxDetector(std::unique_ptr<IInferenceEngine> engine,
                          double confidence_threshold = 0.25, double nms_iou_threshold = 0.45,
                          bool cuda_preprocess = false, bool gpu_decode = true);

    std::vector<Detection> detect(const cv::Mat &frame, DetectionTiming *timing = nullptr);

  private:
    std::unique_ptr<IInferenceEngine> engine_;

    double confidence_threshold_{0.25};
    double nms_iou_threshold_{0.45};
    bool cuda_preprocess_{false};
    bool gpu_decode_{false};
};

} // namespace edge_ai