#include <opencv2/core.hpp>
#include <edge_ai/preprocess.hpp>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <edge_ai/cuda_preprocess.hpp>
#include <cstdlib>
#include <edge_ai/trt_engine.hpp>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace edge_ai
{

void TrtLogger::log(Severity severity,
                    const char *msg) noexcept // noexcept：这个函数承诺不让异常传播到调用者
{
    // 只输出警告及更严重的日志
    if (severity <= Severity::kWARNING)
    {
        std::cerr << "[TensorRT] " << msg << '\n';
    }
}

// 构造函数：输入：Builder将ONNX优化成Engine文件；过程：Runtime加载Engine文件；Engine表示优化好的模型；Context是给GPU执行的对象
TrtEngine::TrtEngine(const std::string &engine_path, bool cuda_graph) : cuda_graph_(cuda_graph)
{
    // 1.初始化file对象：打开并读取二进制 engine文件
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open TensorRT engine: " + engine_path);
    }

    // 2.获取文件大小
    const std::streamsize file_size = file.tellg();
    if (file_size <= 0)
    {
        throw std::runtime_error("TensorRT engine file is empty or invalid");
    }

    // 3.申请CPU一块连续的内存存放Engine数据
    std::vector<char> engine_data(static_cast<std::size_t>(file_size));

    // 4.将文件内容读到CPU内存中
    file.seekg(0, std::ios::beg);
    if (!file.read(engine_data.data(), file_size))
    {
        throw std::runtime_error("Failed to read TensorRT engine file");
    }

    //======================== TensorRT api=========================================
    // 1.创建IRuntime 让runtime_管理IRuntime指针
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_)
    {
        throw std::runtime_error("Failed to create TensorRT Runtime");
    }

    // 2.反序列化Engine：加载已有的执行计划、创建运行时所需的内部结构与资源
    // runtime_先反序列化，再让engine_管理指针
    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (!engine_)
    {
        throw std::runtime_error("Failed to deserialize TensorRT Engine");
    }

    // 3.创建执行上下文：用于实际推理
    context_.reset(engine_->createExecutionContext());
    if (!context_)
    {
        throw std::runtime_error("Failed to create TensorRT execution context");
    }

    // 4.获取TRT engine的输入和输出信息
    // 当前 YOLOv8n 模型预期只有 1 个输入、1 个输出
    if (engine_->getNbIOTensors() != 2)
    {
        throw std::runtime_error("Expected exactly 2 I/O tensors");
    }
    for (int i = 0; i < engine_->getNbIOTensors(); ++i)
    {
        const char *name = engine_->getIOTensorName(i);
        if (name == nullptr)
        {
            throw std::runtime_error("Failed to get tensor name");
        }

        const auto mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT)
            input_name_ = name;
        else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
            output_name_ = name;
    }

    if (input_name_.empty() || output_name_.empty())
    {
        throw std::runtime_error("Tensor I/O name error");
    }

    // 5.检查Engine的输入输出Tensor形状和数据类型
    const auto in_shape = engine_->getTensorShape(input_name_.c_str());
    const auto out_shape = engine_->getTensorShape(output_name_.c_str());
    // 判断输入输出格式
    if (in_shape.nbDims != 4 || in_shape.d[0] != 1 || in_shape.d[1] != 3 || in_shape.d[2] != 640 ||
        in_shape.d[3] != 640)
    {
        throw std::runtime_error("Unsupported input shape");
    }
    if (out_shape.nbDims != 3 || out_shape.d[0] != 1 || out_shape.d[1] != 84 ||
        out_shape.d[2] != 8400)
    {
        throw std::runtime_error("Unsupported output shape");
    }
    // 当前统一接口使用 float，所以先要求 I/O 为FP32
    if (engine_->getTensorDataType(input_name_.c_str()) != nvinfer1::DataType::kFLOAT ||
        engine_->getTensorDataType(output_name_.c_str()) != nvinfer1::DataType::kFLOAT)
    {
        throw std::runtime_error("Unsupported TensorRT I/O data type");
    }
}

// 每一帧使用 GPU 进行推理
std::vector<float> TrtEngine::infer(const std::vector<float> &input)
{
    struct GpuBenchTimer
    {
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        std::vector<float> samples;
        std::string path;
        bool enabled = false;

        GpuBenchTimer()
        {
            const char *p = std::getenv("EDGE_P7_GPU_TIMES");
            if (!p || !*p)
                return;
            path = p;
            if (cudaEventCreate(&begin) != cudaSuccess)
                throw std::runtime_error("P7 event begin create failed");
            if (cudaEventCreate(&end) != cudaSuccess)
            {
                cudaEventDestroy(begin);
                begin = nullptr;
                throw std::runtime_error("P7 event end create failed");
            }
            enabled = true;
        }

        ~GpuBenchTimer()
        {
            if (!enabled)
                return;
            std::ofstream out(path);
            for (float ms : samples)
                out << ms << '\n';
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
    };

    static thread_local GpuBenchTimer bench;
    constexpr std::size_t expected_elements = 1 * 3 * 640 * 640;
    if (input.size() != expected_elements)
    {
        throw std::invalid_argument("Input tensor size mismatch");
    }

    // 1.第一次推理时申请显存，以后复用
    // 输入显存申请
    const std::size_t input_bytes = input.size() * sizeof(float);
    if (device_input_ == nullptr)
    {
        const cudaError_t err = cudaMalloc(&device_input_, input_bytes);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
        }
    }
    // 输出显存申请
    const std::size_t output_bytes = 1 * 84 * 8400 * sizeof(float);
    if (device_output_ == nullptr)
    {
        const cudaError_t err = cudaMalloc(&device_output_, output_bytes);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
        }
    }

    // 2.第一次推理时创建CUDA Stream，以后复用
    if (stream_ == nullptr)
    {
        const cudaError_t err = cudaStreamCreate(&stream_);
        if (err != cudaSuccess)
        {
            throw std::runtime_error(std::string("cudaStreamCreate failed: ") +
                                     cudaGetErrorString(err));
        }
    }

    // 3.创建CPU输出数组
    constexpr std::size_t output_elements = 1 * 84 * 8400;
    std::vector<float> output(output_elements);

    // 4.通过stream命令从CPU向GPU复制传输input数据（输入张量数组）
    cudaError_t err =
        cudaMemcpyAsync(device_input_, input.data(), input_bytes, cudaMemcpyHostToDevice, stream_);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string("H2D copy failed: ") + cudaGetErrorString(err));
    }

    // 5.绑定模型Tensor名称和GPU显存地址
    if (!context_->setTensorAddress(input_name_.c_str(), device_input_) ||
        !context_->setTensorAddress(output_name_.c_str(), device_output_))
    {
        throw std::runtime_error("setTensorAddress failed");
    }

    // CUDA Event 测量 enqueue 对应的设备执行区间
    if (bench.enabled && cudaEventRecord(bench.begin, stream_) != cudaSuccess)
        throw std::runtime_error("P7 event begin record failed");

    // 6.提交TensorRT GPU推理任务
    if (!context_->enqueueV3(stream_))
    {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }

    if (bench.enabled && cudaEventRecord(bench.end, stream_) != cudaSuccess)
        throw std::runtime_error("P7 event end record failed");

    // 7.通过stream命令从GPU向CPU复制传输output数据（输出张量数组）
    err = cudaMemcpyAsync(output.data(), device_output_, output_bytes, cudaMemcpyDeviceToHost,
                          stream_);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string("D2H copy failed: ") + cudaGetErrorString(err));
    }

    // 8.等待当前 Stream 中的任务执行完毕
    err = cudaStreamSynchronize(stream_);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string("CUDA synchronization failed: ") +
                                 cudaGetErrorString(err));
    }

    if (bench.enabled)
    {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, bench.begin, bench.end) != cudaSuccess)
            throw std::runtime_error("P7 CUDA Event timing failed");
        bench.samples.push_back(ms);
    }

    return output;
}

EngineOutput TrtEngine::infer_cuda(const cv::Mat &frame, PreprocessResult &metadata, double &pre_ms,
                                   double &infer_ms, bool gpu_decode, float confidence_threshold)
{
    if (gpu_decode)
    {
        cudaMalloc(reinterpret_cast<void **>(&device_candidates_), 8400 * sizeof(CudaCandidate));
        cudaMalloc(reinterpret_cast<void **>(&device_count_), sizeof(int));
    }

    using Clock = std::chrono::steady_clock;

    if (frame.empty() || frame.type() != CV_8UC3)
        throw std::invalid_argument("CUDA preprocess expects BGR CV_8UC3");

    const int sw = frame.cols;
    const int sh = frame.rows;

    // Same float scale and integer truncation as preprocess_yolo().
    const float scale = std::min(640.0f / static_cast<float>(sw), 640.0f / static_cast<float>(sh));
    const int rw = static_cast<int>(scale * sw);
    const int rh = static_cast<int>(scale * sh);

    if (rw <= 0 || rh <= 0)
        throw std::invalid_argument("Invalid CUDA resize dimensions");

    const int px = (640 - rw) / 2;
    const int py = (640 - rh) / 2;

    metadata.original_width = sw;
    metadata.original_height = sh;
    metadata.scale = scale;
    metadata.pad_x = px;
    metadata.pad_y = py;

    const std::size_t image_bytes = static_cast<std::size_t>(sw) * sh * 3;
    const std::size_t input_bytes = 3 * 640 * 640 * sizeof(float);
    const std::size_t output_bytes = 84 * 8400 * sizeof(float);

    auto check = [](cudaError_t code, const char *what)
    {
        if (code != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
    };

    if (stream_ == nullptr)
        check(cudaStreamCreate(&stream_), "cudaStreamCreate");

    // All allocations occur only on the first frame.
    if (bgr_bytes_ == 0)
    {
        check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_bgr_), image_bytes,
                            cudaHostAllocDefault),
              "cudaHostAlloc");
        check(cudaMalloc(reinterpret_cast<void **>(&device_bgr_), image_bytes), "cudaMalloc BGR");
        bgr_bytes_ = image_bytes;
    }
    if (bgr_bytes_ != image_bytes)
        throw std::runtime_error("Input frame dimensions changed");

    if (!device_input_)
        check(cudaMalloc(&device_input_, input_bytes), "cudaMalloc input");
    if (!device_output_)
        check(cudaMalloc(&device_output_, output_bytes), "cudaMalloc output");
    if (!device_candidates_)
        check(cudaMalloc(reinterpret_cast<void **>(&device_candidates_),
                         8400 * sizeof(CudaCandidate)),
              "cudaMalloc candidates");
    if (!device_count_)
        check(cudaMalloc(reinterpret_cast<void **>(&device_count_), sizeof(int)),
              "cudaMalloc count");
    if (!kernel_start_)
        check(cudaEventCreate(&kernel_start_), "cudaEventCreate start");
    if (!kernel_end_)
        check(cudaEventCreate(&kernel_end_), "cudaEventCreate end");

    const auto pre_begin = Clock::now();

    const std::size_t row_bytes = static_cast<std::size_t>(sw) * 3;
    for (int y = 0; y < sh; ++y)
        std::memcpy(pinned_bgr_ + y * row_bytes, frame.ptr(y), row_bytes);

    check(cudaMemcpyAsync(device_bgr_, pinned_bgr_, image_bytes, cudaMemcpyHostToDevice, stream_),
          "H2D BGR");

    check(cudaEventRecord(kernel_start_, stream_), "Event start");
    cuda_preprocess_launch(device_bgr_, static_cast<float *>(device_input_), sw, sh, rw, rh, px, py,
                           stream_);

    // Check immediately after launching kernel.
    check(cudaGetLastError(), "CUDA preprocess kernel launch");
    check(cudaEventRecord(kernel_end_, stream_), "Event end");
    check(cudaStreamSynchronize(stream_), "CUDA preprocess synchronize");

    float kernel_ms = 0.0f;
    check(cudaEventElapsedTime(&kernel_ms, kernel_start_, kernel_end_), "Event elapsed");
    kernel_samples_.push_back(kernel_ms);

    const auto pre_end = Clock::now();
    pre_ms = std::chrono::duration<double, std::milli>(pre_end - pre_begin).count();

    // device_input_ already holds final FP32 CHW tensor.
    const auto infer_begin = Clock::now();
    EngineOutput result;
    result.gpu_decoded = gpu_decode;

    if (!context_->setTensorAddress(input_name_.c_str(), device_input_) ||
        !context_->setTensorAddress(output_name_.c_str(), device_output_))
        throw std::runtime_error("TensorRT setTensorAddress failed");

    const bool use_graph = cuda_graph_;

    if (use_graph && !graph_exec_)
    {
        // Initialize TensorRT before graph capture.
        if (!context_->enqueueV3(stream_))
            throw std::runtime_error("TensorRT graph warmup failed");
        check(cudaStreamSynchronize(stream_), "Graph warmup sync");

        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "Graph begin capture");

        if (!context_->enqueueV3(stream_))
        {
            (void)cudaStreamEndCapture(stream_, &graph);
            if (graph)
                (void)cudaGraphDestroy(graph);
            throw std::runtime_error("TensorRT graph capture failed");
        }

        const auto status_end = cudaStreamEndCapture(stream_, &graph);
        if (status_end != cudaSuccess)
        {
            if (graph)
                (void)cudaGraphDestroy(graph);
            check(status_end, "Graph end capture");
        }
        const auto status = cudaGraphInstantiate(&graph_exec_, graph, 0);
        (void)cudaGraphDestroy(graph);
        check(status, "Graph instantiate");
    }

    if (use_graph)
        check(cudaGraphLaunch(graph_exec_, stream_), "Graph launch");
    else if (!context_->enqueueV3(stream_))
        throw std::runtime_error("TensorRT enqueueV3 failed");

    if (gpu_decode)
    {
        cuda_postprocess_launch(static_cast<const float *>(device_output_), 8400,
                                confidence_threshold, device_candidates_, device_count_, stream_);

        // D2H 获取有效候选框数量
        int count = 0;
        check(cudaMemcpyAsync(&count, device_count_, sizeof(int), cudaMemcpyDeviceToHost, stream_),
              "D2H candidate count");
        check(cudaStreamSynchronize(stream_), "Synchronize candidate count");

        // 检查候选框数量是否合
        if (count < 0 || count > 8400)
            throw std::runtime_error("Invalid GPU candidate count");

        // 调整 result.candidates 大小
        result.candidates.resize(count);

        // D2H 获取有效候选框数据
        if (count > 0)
        {
            check(cudaMemcpyAsync(result.candidates.data(), device_candidates_,
                                  count * sizeof(CudaCandidate), cudaMemcpyDeviceToHost, stream_),
                  "D2H candidates");
            check(cudaStreamSynchronize(stream_), "Synchronize candidates");
        }
    }
    else
    {
        result.raw_output.resize(84 * 8400);
        check(cudaMemcpyAsync(result.raw_output.data(), device_output_, output_bytes,
                              cudaMemcpyDeviceToHost, stream_),
              "D2H output");
        check(cudaStreamSynchronize(stream_), "Synchronize output");
    }

    infer_ms = std::chrono::duration<double, std::milli>(Clock::now() - infer_begin).count();

    return result;
}

TrtEngine::~TrtEngine()
{
    if (graph_exec_)
        cudaGraphExecDestroy(graph_exec_);
    if (const char *path = std::getenv("EDGE_P7_KERNEL_TIMES"))
    {
        std::ofstream out(path);
        for (float ms : kernel_samples_)
            out << ms << '\n';
    }

    if (stream_ != nullptr)
    {
        // 等待当前 Stream 中的任务执行完毕，然后销毁
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }

    if (kernel_start_)
        cudaEventDestroy(kernel_start_);
    if (kernel_end_)
        cudaEventDestroy(kernel_end_);
    if (device_bgr_)
        cudaFree(device_bgr_);
    if (pinned_bgr_)
        cudaFreeHost(pinned_bgr_);

    if (device_input_ != nullptr)
    {
        cudaFree(device_input_);
    }
    if (device_output_ != nullptr)
    {
        cudaFree(device_output_);
    }

    if (device_candidates_)
    {
        cudaFree(device_candidates_);
    }
    if (device_count_)
    {
        cudaFree(device_count_);
    }
}
} // namespace edge_ai
