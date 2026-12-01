#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        cudaError_t err = (call);                                                                  \
        if (err != cudaSuccess)                                                                    \
        {                                                                                          \
            std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));                     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

using Clock = std::chrono::steady_clock;

// GPU：每个线程处理一个像素
__global__ void preprocess_kernel(const unsigned char *bgr, float *output, int pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= pixels)
        return;

    int offset = i * 3;

    float b = bgr[offset] / 255.0f;
    float g = bgr[offset + 1] / 255.0f;
    float r = bgr[offset + 2] / 255.0f;

    output[i] = r;
    output[pixels + i] = g;
    output[2 * pixels + i] = b;
}

// CPU：执行完全相同的计算
void cpu_preprocess(const unsigned char *bgr, float *output, int pixels)
{
    for (int i = 0; i < pixels; ++i)
    {
        int offset = i * 3;

        output[i] = bgr[offset + 2] / 255.0f;
        output[pixels + i] = bgr[offset + 1] / 255.0f;
        output[2 * pixels + i] = bgr[offset] / 255.0f;
    }
}

int main()
{
    constexpr int W = 640;
    constexpr int H = 640;
    constexpr int N = W * H;
    constexpr int REPEAT = 100;

    constexpr size_t input_bytes = N * 3;
    constexpr size_t output_bytes = N * 3 * sizeof(float);

    std::vector<unsigned char> input(input_bytes);
    std::vector<float> cpu_output(N * 3);
    std::vector<float> gpu_output(N * 3);

    // 构造相同的测试输入
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<unsigned char>(i % 256);

    unsigned char *d_input = nullptr;
    float *d_output = nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_input), input_bytes));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_output), output_bytes));

    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

    // 预热：避免首次 CUDA 初始化影响结果
    for (int i = 0; i < 10; ++i)
    {
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice));

        preprocess_kernel<<<blocks, threads>>>(d_input, d_output, N);

        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // CPU 预热
    for (int i = 0; i < 5; ++i)
        cpu_preprocess(input.data(), cpu_output.data(), N);

    // 1. CPU Benchmark
    auto cpu_start = Clock::now();

    for (int i = 0; i < REPEAT; ++i)
        cpu_preprocess(input.data(), cpu_output.data(), N);

    auto cpu_end = Clock::now();

    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count() / REPEAT;

    // CUDA Events：测量 GPU Kernel 时间
    cudaEvent_t start_event, end_event;

    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&end_event));

    double h2d_ms = 0;
    double kernel_ms = 0;
    double d2h_ms = 0;
    double gpu_total_ms = 0;

    for (int i = 0; i < REPEAT; ++i)
    {
        auto total_start = Clock::now();

        // 2. CPU -> GPU
        auto h2d_start = Clock::now();

        CUDA_CHECK(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice));

        auto h2d_end = Clock::now();

        // 3. GPU Kernel：使用 CUDA Event
        CUDA_CHECK(cudaEventRecord(start_event));

        preprocess_kernel<<<blocks, threads>>>(d_input, d_output, N);

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(end_event));
        CUDA_CHECK(cudaEventSynchronize(end_event));

        float elapsed = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start_event, end_event));

        // 4. GPU -> CPU
        auto d2h_start = Clock::now();

        CUDA_CHECK(cudaMemcpy(gpu_output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));

        auto d2h_end = Clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(h2d_end - h2d_start).count();

        kernel_ms += elapsed;

        d2h_ms += std::chrono::duration<double, std::milli>(d2h_end - d2h_start).count();

        gpu_total_ms += std::chrono::duration<double, std::milli>(d2h_end - total_start).count();
    }

    // 5. 正确性检查
    float max_error = 0.0f;

    for (int i = 0; i < N * 3; ++i)
    {
        max_error = std::max(max_error, std::fabs(cpu_output[i] - gpu_output[i]));
    }

    std::printf("\n===== P7-5 CUDA Benchmark =====\n");
    std::printf("CPU compute : %.4f ms\n", cpu_ms);
    std::printf("GPU H2D     : %.4f ms\n", h2d_ms / REPEAT);
    std::printf("GPU Kernel  : %.4f ms\n", kernel_ms / REPEAT);
    std::printf("GPU D2H     : %.4f ms\n", d2h_ms / REPEAT);
    std::printf("GPU Total   : %.4f ms\n", gpu_total_ms / REPEAT);
    std::printf("Max error   : %.9f\n", max_error);

    CUDA_CHECK(cudaEventDestroy(start_event));
    CUDA_CHECK(cudaEventDestroy(end_event));
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    if (max_error > 1e-6f)
        return 1;

    std::printf("Result: PASS\n");
    return 0;
}
