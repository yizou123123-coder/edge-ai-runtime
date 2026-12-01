from pathlib import Path
import shutil

changes = {}
new_files = {}

def read(path):
    p = Path(path)
    if p not in changes:
        changes[p] = p.read_text()
    return changes[p]

def replace(path, old, new):
    p = Path(path)
    s = read(path)
    if s.count(old) != 1:
        raise RuntimeError(f"Patch anchor failed: {path}: {old[:90]!r}")
    changes[p] = s.replace(old, new, 1)

def between(path, start, end, replacement):
    p = Path(path)
    s = read(path)
    if s.count(start) != 1 or s.count(end) != 1:
        raise RuntimeError(f"Section anchor failed: {path}")
    i = s.index(start)
    j = s.index(end, i)
    changes[p] = s[:i] + replacement + s[j:]

def include(path, header):
    p = Path(path)
    s = read(path)
    if header not in s:
        changes[p] = header + "\n" + s

def create(path, content):
    p = Path(path)
    if p.exists():
        raise RuntimeError(f"Already exists: {path}")
    new_files[p] = content

if "EDGE_PREPROCESS_DEVICE" in Path("src/runtime.cpp").read_text():
    raise SystemExit("P7-E patch already present; not applying twice")

# ==================================================
# 1. Interface: optional CUDA inference from cv::Mat
# ==================================================
p = "include/edge_ai/inference_engine.hpp"
include(p, "#include <edge_ai/preprocess.hpp>")
include(p, "#include <opencv2/core.hpp>")
include(p, "#include <stdexcept>")

replace(
    p,
    "virtual std::vector<float> infer(const std::vector<float> &input) = 0;",
    """virtual std::vector<float> infer(const std::vector<float> &input) = 0;

    virtual std::vector<float> infer_cuda(
        const cv::Mat &, PreprocessResult &,
        double &, double &)
    {
        throw std::runtime_error("CUDA preprocessing not supported");
    }"""
)

# ==================================================
# 2. Detector: common postprocess, selectable preprocess
# ==================================================
p = "include/edge_ai/detector.hpp"
replace(
    p,
    "double nms_iou_threshold = 0.45);",
    "double nms_iou_threshold = 0.45, bool cuda_preprocess = false);"
)
replace(
    p,
    "double nms_iou_threshold_{0.45};",
    "double nms_iou_threshold_{0.45};\n    bool cuda_preprocess_{false};"
)

p = "src/detector.cpp"
replace(
    p,
    "double nms_iou_threshold)\n",
    "double nms_iou_threshold, bool cuda_preprocess)\n"
)
replace(
    p,
    "nms_iou_threshold_(nms_iou_threshold)\n",
    "nms_iou_threshold_(nms_iou_threshold), cuda_preprocess_(cuda_preprocess)\n"
)

between(
    p,
    "    const auto pre_start = Clock::now();",
    "    const std::size_t num_candidates = 8400;",
    """    PreprocessResult preprocess_result;
    std::vector<float> output;
    double pre_ms = 0.0;
    double infer_ms = 0.0;

    if (cuda_preprocess_)
    {
        output = engine_->infer_cuda(
            frame, preprocess_result, pre_ms, infer_ms);
    }
    else
    {
        const auto pre_start = Clock::now();
        preprocess_result = edge_ai::preprocess_yolo(frame, 640, 640);
        const auto pre_end = Clock::now();

        const auto infer_start = Clock::now();
        output = engine_->infer(preprocess_result.tensor_data);
        const auto infer_end = Clock::now();

        pre_ms = std::chrono::duration<double, std::milli>(
            pre_end - pre_start).count();
        infer_ms = std::chrono::duration<double, std::milli>(
            infer_end - infer_start).count();
    }

"""
)

replace(
    p,
    """    const double pre_ms = std::chrono::duration<double, std::milli>(pre_end - pre_start).count();
    const double infer_ms =
        std::chrono::duration<double, std::milli>(infer_end - infer_start).count();
""",
    ""
)

# ==================================================
# 3. YAML configuration
# ==================================================
p = "include/edge_ai/runtime_config.hpp"
replace(
    p,
    "// 5. 总配置",
    """struct PreprocessConfig
{
    std::string device{"cpu"};
};

// 5. 总配置"""
)
replace(
    p,
    "    InferenceConfig intra_op{};",
    "    InferenceConfig intra_op{};\n    PreprocessConfig preprocess{};"
)

p = "src/config_loader.cpp"
replace(
    p,
    "void validate_startup_config(const RuntimeConfig &config)\n{\n",
    """void validate_startup_config(const RuntimeConfig &config)
{
    if (config.preprocess.device != "cpu" &&
        config.preprocess.device != "cuda")
        throw std::invalid_argument("preprocess.device must be cpu or cuda");
"""
)
replace(
    p,
    "    RuntimeConfig config{};",
    """    RuntimeConfig config{};

    if (root["preprocess"] && root["preprocess"]["device"])
        config.preprocess.device =
            root["preprocess"]["device"].as<std::string>();"""
)

p = "app/main.cpp"
include(p, "#include <filesystem>")
replace(
    p,
    "edge_ai::validate_startup_config(config);",
    """edge_ai::validate_startup_config(config);

            if (config.preprocess.device == "cuda" &&
                std::filesystem::path(config.model.path).extension() != ".engine")
                throw std::invalid_argument(
                    "CUDA preprocessing requires TensorRT .engine");

            if (::setenv("EDGE_PREPROCESS_DEVICE",
                         config.preprocess.device.c_str(), 1) != 0)
                throw std::runtime_error("setenv preprocess failed");"""
)

p = "src/runtime.cpp"
replace(
    p,
    "OnnxDetector detector(std::move(engine), confidence_threshold_, nms_iou_threshold_);",
    """const char* preprocess_device =
            std::getenv("EDGE_PREPROCESS_DEVICE");
        const bool use_cuda_preprocess =
            preprocess_device &&
            std::string(preprocess_device) == "cuda";

        if (use_cuda_preprocess && extension != ".engine")
            throw std::runtime_error(
                "CUDA preprocessing requires TensorRT backend");

        OnnxDetector detector(
            std::move(engine), confidence_threshold_,
            nms_iou_threshold_, use_cuda_preprocess);"""
)

# ==================================================
# 4. CUDA preprocess kernel interface
# ==================================================
create("include/edge_ai/cuda_preprocess.hpp", r'''#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace edge_ai {

void cuda_preprocess_launch(
    const std::uint8_t* src, float* dst,
    int src_w, int src_h, int resized_w, int resized_h,
    int pad_x, int pad_y, cudaStream_t stream);

}
''')

# ==================================================
# 5. Fused CUDA kernel
#    cv::resize INTER_LINEAR uint8 fixed point approximation
# ==================================================
create("src/cuda_preprocess.cu", r'''#include <edge_ai/cuda_preprocess.hpp>
#include <cuda_runtime.h>

namespace edge_ai {

__global__ void fused_letterbox(
    const unsigned char* src, float* dst,
    int sw, int sh, int rw, int rh, int px, int py)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 640 || y >= 640) return;

    const int pos = y * 640 + x;
    const int dx = x - px;
    const int dy = y - py;

    if (dx < 0 || dy < 0 || dx >= rw || dy >= rh)
    {
        const float gray = 114.0f / 255.0f;
        dst[pos] = gray;
        dst[640 * 640 + pos] = gray;
        dst[2 * 640 * 640 + pos] = gray;
        return;
    }

    // OpenCV half-pixel coordinate convention.
    const float sx = (dx + 0.5f) * ((float)sw / rw) - 0.5f;
    const float sy = (dy + 0.5f) * ((float)sh / rh) - 0.5f;

    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    float fx = sx - x0;
    float fy = sy - y0;

    if (x0 < 0) { x0 = 0; fx = 0.f; }
    if (y0 < 0) { y0 = 0; fy = 0.f; }
    if (x0 >= sw - 1) { x0 = sw - 1; fx = 0.f; }
    if (y0 >= sh - 1) { y0 = sh - 1; fy = 0.f; }

    const int x1 = min(x0 + 1, sw - 1);
    const int y1 = min(y0 + 1, sh - 1);

    // OpenCV CV_8U resize uses quantized interpolation coefficients.
    constexpr int SCALE = 2048;
    const int ax1 = __float2int_rn(fx * SCALE);
    const int ay1 = __float2int_rn(fy * SCALE);
    const int ax0 = SCALE - ax1;
    const int ay0 = SCALE - ay1;

    const int i00 = (y0 * sw + x0) * 3;
    const int i01 = (y0 * sw + x1) * 3;
    const int i10 = (y1 * sw + x0) * 3;
    const int i11 = (y1 * sw + x1) * 3;

    // Source BGR; destination planar RGB.
    for (int c = 0; c < 3; ++c)
    {
        const int channel = 2 - c;
        const int v =
            (src[i00 + channel] * ax0 * ay0 +
             src[i01 + channel] * ax1 * ay0 +
             src[i10 + channel] * ax0 * ay1 +
             src[i11 + channel] * ax1 * ay1 +
             (1 << 21)) >> 22;
        dst[c * 640 * 640 + pos] = v * (1.0f / 255.0f);
    }
}

void cuda_preprocess_launch(
    const std::uint8_t* src, float* dst,
    int sw, int sh, int rw, int rh,
    int px, int py, cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid(40, 40);
    fused_letterbox<<<grid, block, 0, stream>>>(
        src, dst, sw, sh, rw, rh, px, py);
}

}
''')

# ==================================================
# 6. TensorRT engine GPU buffers / timing
# ==================================================
p = "include/edge_ai/trt_engine.hpp"
replace(
    p,
    "    std::vector<float> infer(const std::vector<float> &input) override;",
    """    std::vector<float> infer(const std::vector<float> &input) override;

    std::vector<float> infer_cuda(
        const cv::Mat &frame, PreprocessResult &metadata,
        double &pre_ms, double &infer_ms) override;"""
)
replace(
    p,
    "    cudaStream_t stream_{nullptr};",
    """    cudaStream_t stream_{nullptr};

    std::uint8_t* pinned_bgr_{nullptr};
    std::uint8_t* device_bgr_{nullptr};
    std::size_t bgr_bytes_{0};
    cudaEvent_t kernel_start_{nullptr};
    cudaEvent_t kernel_end_{nullptr};
    std::vector<float> kernel_samples_;"""
)

p = "src/trt_engine.cpp"
for h in (
    "#include <edge_ai/cuda_preprocess.hpp>",
    "#include <chrono>",
    "#include <algorithm>",
    "#include <cstring>",
    "#include <fstream>",
    "#include <cstdlib>",
):
    include(p, h)

cuda_method = r'''
std::vector<float> TrtEngine::infer_cuda(
    const cv::Mat &frame, PreprocessResult &metadata,
    double &pre_ms, double &infer_ms)
{
    using Clock = std::chrono::steady_clock;

    if (frame.empty() || frame.type() != CV_8UC3)
        throw std::invalid_argument("CUDA preprocess expects BGR CV_8UC3");

    const int sw = frame.cols;
    const int sh = frame.rows;

    // Same float scale and integer truncation as preprocess_yolo().
    const float scale = std::min(
        640.0f / static_cast<float>(sw),
        640.0f / static_cast<float>(sh));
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

    const std::size_t image_bytes =
        static_cast<std::size_t>(sw) * sh * 3;
    const std::size_t input_bytes = 3 * 640 * 640 * sizeof(float);
    const std::size_t output_bytes = 84 * 8400 * sizeof(float);

    auto check = [](cudaError_t code, const char* what) {
        if (code != cudaSuccess)
            throw std::runtime_error(
                std::string(what) + ": " + cudaGetErrorString(code));
    };

    if (stream_ == nullptr)
        check(cudaStreamCreate(&stream_), "cudaStreamCreate");

    // All allocations occur only on the first frame.
    if (bgr_bytes_ == 0)
    {
        check(cudaHostAlloc(
            reinterpret_cast<void**>(&pinned_bgr_),
            image_bytes, cudaHostAllocDefault), "cudaHostAlloc");
        check(cudaMalloc(
            reinterpret_cast<void**>(&device_bgr_),
            image_bytes), "cudaMalloc BGR");
        bgr_bytes_ = image_bytes;
    }
    if (bgr_bytes_ != image_bytes)
        throw std::runtime_error("Input frame dimensions changed");

    if (!device_input_)
        check(cudaMalloc(&device_input_, input_bytes), "cudaMalloc input");
    if (!device_output_)
        check(cudaMalloc(&device_output_, output_bytes), "cudaMalloc output");

    if (!kernel_start_)
        check(cudaEventCreate(&kernel_start_), "cudaEventCreate start");
    if (!kernel_end_)
        check(cudaEventCreate(&kernel_end_), "cudaEventCreate end");

    const auto pre_begin = Clock::now();

    const std::size_t row_bytes = static_cast<std::size_t>(sw) * 3;
    for (int y = 0; y < sh; ++y)
        std::memcpy(pinned_bgr_ + y * row_bytes,
                    frame.ptr(y), row_bytes);

    check(cudaMemcpyAsync(
        device_bgr_, pinned_bgr_, image_bytes,
        cudaMemcpyHostToDevice, stream_), "H2D BGR");

    check(cudaEventRecord(kernel_start_, stream_), "Event start");
    cuda_preprocess_launch(
        device_bgr_, static_cast<float*>(device_input_),
        sw, sh, rw, rh, px, py, stream_);

    // Check immediately after launching kernel.
    check(cudaGetLastError(), "CUDA preprocess kernel launch");
    check(cudaEventRecord(kernel_end_, stream_), "Event end");
    check(cudaStreamSynchronize(stream_), "CUDA preprocess synchronize");

    float kernel_ms = 0.0f;
    check(cudaEventElapsedTime(
        &kernel_ms, kernel_start_, kernel_end_), "Event elapsed");
    kernel_samples_.push_back(kernel_ms);

    const auto pre_end = Clock::now();
    pre_ms = std::chrono::duration<double, std::milli>(
        pre_end - pre_begin).count();

    // device_input_ already holds final FP32 CHW tensor.
    const auto infer_begin = Clock::now();
    std::vector<float> output(84 * 8400);

    if (!context_->setTensorAddress(input_name_.c_str(), device_input_) ||
        !context_->setTensorAddress(output_name_.c_str(), device_output_))
        throw std::runtime_error("TensorRT setTensorAddress failed");

    if (!context_->enqueueV3(stream_))
        throw std::runtime_error("TensorRT enqueueV3 failed");

    check(cudaMemcpyAsync(
        output.data(), device_output_, output_bytes,
        cudaMemcpyDeviceToHost, stream_), "D2H output");

    check(cudaStreamSynchronize(stream_), "TensorRT synchronize");

    infer_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - infer_begin).count();
    return output;
}

'''

replace(
    p,
    "TrtEngine::~TrtEngine()",
    cuda_method + "TrtEngine::~TrtEngine()"
)
replace(
    p,
    "TrtEngine::~TrtEngine()\n{\n",
    r'''TrtEngine::~TrtEngine()
{
    if (const char* path = std::getenv("EDGE_P7_KERNEL_TIMES"))
    {
        std::ofstream out(path);
        for (float ms : kernel_samples_)
            out << ms << '\n';
    }
    if (kernel_start_) cudaEventDestroy(kernel_start_);
    if (kernel_end_) cudaEventDestroy(kernel_end_);
    if (device_bgr_) cudaFree(device_bgr_);
    if (pinned_bgr_) cudaFreeHost(pinned_bgr_);
'''
)

# ==================================================
# 7. Build integration
# ==================================================
p = "CMakeLists.txt"
s = read(p)
changes[Path(p)] = s + r'''

# P7-E: CUDA preprocessing
if(EDGE_ENABLE_TENSORRT)
    enable_language(CUDA)
    target_sources(edge_trt_backend PRIVATE src/cuda_preprocess.cu)
    set_target_properties(edge_trt_backend PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)

    add_executable(cuda_preprocess_alignment_test
        tests/cuda_preprocess_alignment_test.cpp)
    target_link_libraries(cuda_preprocess_alignment_test PRIVATE
        edge_runtime_core edge_trt_backend CUDA::cudart)
    add_test(NAME cuda_preprocess_alignment_test
        COMMAND cuda_preprocess_alignment_test)
    set_tests_properties(cuda_preprocess_alignment_test
        PROPERTIES LABELS "gpu")
endif()
'''

# ==================================================
# 8. GPU vs CPU preprocessing correctness test
# ==================================================
create("tests/cuda_preprocess_alignment_test.cpp", r'''#include <edge_ai/cuda_preprocess.hpp>
#include <edge_ai/preprocess.hpp>

#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main()
{
    constexpr int TW = 640;
    constexpr int TH = 640;

    // Identity-scale case + two actual resize cases.
    const std::vector<cv::Size> sizes = {
        {640, 480}, {320, 240}, {853, 479}
    };

    try
    {
        for (const auto& sz : sizes)
        {
            cv::Mat img(sz.height, sz.width, CV_8UC3);
            cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(256));

            auto cpu = edge_ai::preprocess_yolo(img, TW, TH);

            const int rw = static_cast<int>(cpu.scale * sz.width);
            const int rh = static_cast<int>(cpu.scale * sz.height);
            const std::size_t in_bytes = img.total() * img.elemSize();
            const std::size_t out_bytes =
                cpu.tensor_data.size() * sizeof(float);

            unsigned char* device_src = nullptr;
            float* device_dst = nullptr;

            auto check = [](cudaError_t e) {
                if (e != cudaSuccess)
                    throw std::runtime_error(cudaGetErrorString(e));
            };

            check(cudaMalloc(
                reinterpret_cast<void**>(&device_src), in_bytes));
            check(cudaMalloc(
                reinterpret_cast<void**>(&device_dst), out_bytes));
            check(cudaMemcpy(
                device_src, img.data, in_bytes,
                cudaMemcpyHostToDevice));

            edge_ai::cuda_preprocess_launch(
                device_src, device_dst,
                sz.width, sz.height, rw, rh,
                cpu.pad_x, cpu.pad_y, nullptr);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());

            std::vector<float> gpu(cpu.tensor_data.size());
            check(cudaMemcpy(
                gpu.data(), device_dst, out_bytes,
                cudaMemcpyDeviceToHost));

            double max_error = 0.0;
            for (std::size_t i = 0; i < gpu.size(); ++i)
                max_error = std::max(
                    max_error,
                    static_cast<double>(
                        std::abs(gpu[i] - cpu.tensor_data[i])));

            std::cout << sz.width << 'x' << sz.height
                      << " max_error=" << max_error << '\n';

            cudaFree(device_src);
            cudaFree(device_dst);

            if (max_error > 2.0 / 255.0 + 1e-7)
                return 1;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
''')

# Verify all changes before touching actual sources.
for p, content in changes.items():
    backup = Path(str(p) + ".p7e.bak")
    if not backup.exists():
        shutil.copy2(p, backup)

for p, content in changes.items():
    p.write_text(content)
    print("PATCHED", p)

for p, content in new_files.items():
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    print("CREATED", p)

print("P7-E source patch complete.")
