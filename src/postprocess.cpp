#include <edge_ai/postprocess.hpp>

#include <algorithm>
#include <utility>
#include <vector>

namespace edge_ai
{

// 计算两个候选框的 IoU
float compute_iou(const cv::Rect2f &a, const cv::Rect2f &b)
{
    const float inter_left = std::max(a.x, b.x);
    const float inter_top = std::max(a.y, b.y);
    const float inter_right = std::min(a.x + a.width, b.x + b.width);
    const float inter_bottom = std::min(a.y + a.height, b.y + b.height);

    const float inter_width = std::max(inter_right - inter_left, 0.0F);
    const float inter_height = std::max(inter_bottom - inter_top, 0.0F);

    const float inter_area = inter_width * inter_height;

    const float area_a = a.width * a.height;
    const float area_b = b.width * b.height;
    const float union_area = area_a + area_b - inter_area;

    if (union_area <= 0.0F)
    {
        return 0.0F;
    }

    return inter_area / union_area;
}

// NMS：按置信度降序抑制同类别重叠框
std::vector<Detection> apply_nms(std::vector<Detection> candidates, float iou_threshold)
{
    std::sort(candidates.begin(), candidates.end(), [](const Detection &lhs, const Detection &rhs)
              { return lhs.confidence > rhs.confidence; });

    std::vector<Detection> kept_detections;

    for (const auto &candidate : candidates)
    {
        bool should_suppress = false;

        for (const auto &kept : kept_detections)
        {
            if (candidate.class_id == kept.class_id)
            {
                if (compute_iou(candidate.box, kept.box) > iou_threshold)
                {
                    should_suppress = true;
                    break;
                }
            }
        }

        if (!should_suppress)
        {
            kept_detections.push_back(candidate);
        }
    }

    return kept_detections;
}

// CPU/GPU 共用辅助函数：NMS + 坐标还原
static std::vector<Detection> finalize_detections(std::vector<Detection> candidates,
                                                  const PreprocessResult &preprocess,
                                                  float nms_iou_threshold)
{
    auto final_detections = apply_nms(std::move(candidates), nms_iou_threshold);

    const float original_w = static_cast<float>(preprocess.original_width);

    const float original_h = static_cast<float>(preprocess.original_height);

    std::vector<Detection> valid_detections;
    valid_detections.reserve(final_detections.size());

    for (const auto &candidate : final_detections)
    {
        // 逆向还原到原图坐标
        const float raw_x1 = (candidate.box.x - preprocess.pad_x) / preprocess.scale;

        const float raw_y1 = (candidate.box.y - preprocess.pad_y) / preprocess.scale;

        const float raw_w = candidate.box.width / preprocess.scale;

        const float raw_h = candidate.box.height / preprocess.scale;

        const float raw_x2 = raw_x1 + raw_w;
        const float raw_y2 = raw_y1 + raw_h;

        // 限制在原图有效区域内
        const float x1 = std::clamp(raw_x1, 0.0F, original_w);
        const float y1 = std::clamp(raw_y1, 0.0F, original_h);
        const float x2 = std::clamp(raw_x2, 0.0F, original_w);
        const float y2 = std::clamp(raw_y2, 0.0F, original_h);

        // 丢弃裁剪后的无效框
        if (x2 <= x1 || y2 <= y1)
        {
            continue;
        }

        Detection det;
        det.class_id = candidate.class_id;
        det.confidence = candidate.confidence;
        det.box = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);

        valid_detections.push_back(det);
    }

    return valid_detections;
}

// CPU Decode 路径
std::vector<Detection> postprocess_yolo(const float *output_data, std::size_t num_candidates,
                                        const PreprocessResult &preprocess,
                                        float confidence_threshold, float nms_iou_threshold)
{
    std::vector<Detection> candidates;

    if (output_data == nullptr || num_candidates == 0)
    {
        return candidates;
    }

    constexpr int num_classes = 80;

    std::vector<float> best_scores(num_candidates, 0.0F);
    std::vector<int> best_classes(num_candidates, -1);

    // 按类别连续扫描所有候选框
    for (int c = 0; c < num_classes; ++c)
    {
        const float *scores = output_data + (4 + c) * num_candidates;

        for (std::size_t i = 0; i < num_candidates; ++i)
        {
            if (scores[i] > best_scores[i])
            {
                best_scores[i] = scores[i];
                best_classes[i] = c;
            }
        }
    }

    // 按原始候选框顺序生成 Detection
    for (std::size_t i = 0; i < num_candidates; ++i)
    {
        const float max_score = best_scores[i];

        if (max_score < confidence_threshold)
        {
            continue;
        }

        const float cx = output_data[i];
        const float cy = output_data[num_candidates + i];
        const float w = output_data[2 * num_candidates + i];
        const float h = output_data[3 * num_candidates + i];

        if (w <= 0 || h <= 0)
        {
            continue;
        }

        Detection det;
        det.class_id = best_classes[i];
        det.confidence = max_score;

        det.box = cv::Rect2f(cx - w * 0.5F, cy - h * 0.5F, w, h);

        candidates.push_back(det);
    }

    // 调用公共后处理函数
    return finalize_detections(std::move(candidates), preprocess, nms_iou_threshold);
}

// GPU Decode 路径
std::vector<Detection> postprocess_decoded(std::vector<CudaCandidate> candidates,
                                           const PreprocessResult &preprocess,
                                           float nms_iou_threshold)
{
    // 恢复 GPU 压缩前的候选框顺序
    std::sort(candidates.begin(), candidates.end(),
              [](const CudaCandidate &lhs, const CudaCandidate &rhs)
              { return lhs.candidate_id < rhs.candidate_id; });

    std::vector<Detection> detections;
    detections.reserve(candidates.size());

    // CudaCandidate -> Detection
    for (const auto &candidate : candidates)
    {
        Detection det;

        det.class_id = candidate.class_id;
        det.confidence = candidate.score;

        det.box = cv::Rect2f(candidate.cx - candidate.w * 0.5F, candidate.cy - candidate.h * 0.5F,
                             candidate.w, candidate.h);

        detections.push_back(det);
    }

    // 调用公共后处理函数
    return finalize_detections(std::move(detections), preprocess, nms_iou_threshold);
}

} // namespace edge_ai