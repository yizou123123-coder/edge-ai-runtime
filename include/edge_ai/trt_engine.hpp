#pragma once

#include <edge_ai/inference_engine.hpp>
#include <edge_ai/cuda_postprocess.hpp>

#include <cuda_runtime_api.h>
#include <NvInfer.h>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace edge_ai
{

// TensorRT 日志实现
class TrtLogger final : public nvinfer1::ILogger
{
  public:
    void log(Severity severity, const char *msg) noexcept override;
};

class TrtEngine final : public IInferenceEngine
{
  public:
    explicit TrtEngine(const std::string &engine_path, bool cuda_graph = true);

    ~TrtEngine() override;

    // 统一 infer() 接口
    std::vector<float> infer(const std::vector<float> &input) override;

    EngineOutput infer_cuda(const cv::Mat &frame, PreprocessResult &metadata, double &pre_ms,
                            double &infer_ms, bool gpu_decode, float confidence_threshold) override;

  private:
    TrtLogger logger_;

    // 三个 TensorRT 对象
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::string input_name_;
    std::string output_name_;

    // GPU 显存指针
    void *device_input_{nullptr};
    void *device_output_{nullptr};

    CudaCandidate *device_candidates_{nullptr};
    int *device_count_{nullptr};

    // CUDA 工作队列：存放操作命令而非数据
    cudaStream_t stream_{nullptr};
    cudaGraphExec_t graph_exec_{nullptr};
    bool cuda_graph_{true};

    std::uint8_t *pinned_bgr_{nullptr};
    std::uint8_t *device_bgr_{nullptr};
    std::size_t bgr_bytes_{0};
    cudaEvent_t kernel_start_{nullptr};
    cudaEvent_t kernel_end_{nullptr};
    std::vector<float> kernel_samples_;
};

} // namespace edge_ai
