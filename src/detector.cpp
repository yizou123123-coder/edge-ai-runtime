#include <edge_ai/detector.hpp>
#include <edge_ai/ort_cpu_engine.hpp>
#include <edge_ai/preprocess.hpp>

#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <string>

namespace edge_ai
{

OnnxDetector::OnnxDetector(std::unique_ptr<IInferenceEngine> engine, double confidence_threshold,
                           double nms_iou_threshold, bool cuda_preprocess, bool gpu_decode)
    : engine_(std::move(engine)), confidence_threshold_(confidence_threshold),
      nms_iou_threshold_(nms_iou_threshold), cuda_preprocess_(cuda_preprocess),
      gpu_decode_(cuda_preprocess && gpu_decode)
{
    if (!engine_)
    {
        throw std::invalid_argument("Null inference engine");
    }
    if (!std::isfinite(confidence_threshold_) || confidence_threshold_ < 0 ||
        confidence_threshold_ > 1)
    {
        throw std::invalid_argument("confidence_threshold_ error");
    }
    if (!std::isfinite(nms_iou_threshold_) || nms_iou_threshold_ < 0 || nms_iou_threshold_ > 1)
    {
        throw std::invalid_argument("nms_iou_threshold_ error");
    }
}

std::vector<Detection> OnnxDetector::detect(const cv::Mat &frame, DetectionTiming *timing)
{
    using Clock = std::chrono::steady_clock;
    if (frame.empty())
    {
        throw std::invalid_argument("OnnxDetector received an empty frame");
    }

    PreprocessResult preprocess_result;
    EngineOutput result;
    double pre_ms = 0.0;
    double infer_ms = 0.0;
    const bool gpu_decode = gpu_decode_;

    if (cuda_preprocess_)
    {
        result = engine_->infer_cuda(frame, preprocess_result, pre_ms, infer_ms, gpu_decode,
                                     static_cast<float>(confidence_threshold_));
    }

    else
    {
        const auto pre_start = Clock::now();
        preprocess_result = edge_ai::preprocess_yolo(frame, 640, 640);
        const auto pre_end = Clock::now();

        const auto infer_start = Clock::now();
        result.raw_output = engine_->infer(preprocess_result.tensor_data);
        const auto infer_end = Clock::now();

        pre_ms = std::chrono::duration<double, std::milli>(pre_end - pre_start).count();
        infer_ms = std::chrono::duration<double, std::milli>(infer_end - infer_start).count();
    }

    const std::size_t num_candidates = 8400;
    const auto post_start = Clock::now();

    std::vector<Detection> detections;

    if (result.gpu_decoded)
    {
        detections = edge_ai::postprocess_decoded(std::move(result.candidates), preprocess_result,
                                                  static_cast<float>(nms_iou_threshold_));
    }
    else
    {
        detections = edge_ai::postprocess_yolo(
            result.raw_output.data(), num_candidates, preprocess_result,
            static_cast<float>(confidence_threshold_), static_cast<float>(nms_iou_threshold_));
    }

    const auto post_end = Clock::now();

    const double post_ms = std::chrono::duration<double, std::milli>(post_end - post_start).count();

    if (timing != nullptr)
    {
        timing->preprocess_ms = pre_ms;
        timing->inference_ms = infer_ms;
        timing->postprocess_ms = post_ms;
    }

    return detections;
}
} // namespace edge_ai