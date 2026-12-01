#include <stdexcept>
#pragma once

#include <edge_ai/decoded_candidate.hpp>
#include <vector>

namespace cv
{
class Mat;
}

namespace edge_ai
{
struct PreprocessResult;

struct EngineOutput
{
    std::vector<float> raw_output;
    std::vector<CudaCandidate> candidates;
    bool gpu_decoded{false};
};

class IInferenceEngine
{
  public:
    virtual ~IInferenceEngine() = default;

    virtual std::vector<float> infer(const std::vector<float> &input) = 0;

    virtual EngineOutput infer_cuda(const cv::Mat &, PreprocessResult &, double &, double &, bool,
                                    float)
    {
        throw std::runtime_error("CUDA inference not supported");
    }
};

} // namespace edge_ai
