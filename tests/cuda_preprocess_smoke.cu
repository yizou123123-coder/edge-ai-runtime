#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// 每个 GPU 线程处理一个像素
// 由 CPU 端代码启动，在 GPU 上执行
__global__ void preprocess_kernel(const unsigned char *bgr, float *output, int width, int height)
{
    // 当前线程负责的像素编号
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    int pixels = width * height;

    // 防止访问数组边界之外的内存
    if (i >= pixels)
        return;

    // 输入：BGR，HWC 布局
    int offset = i * 3;

    float b = bgr[offset + 0] / 255.0f;
    float g = bgr[offset + 1] / 255.0f;
    float r = bgr[offset + 2] / 255.0f;

    // 输出：RGB，CHW 布局
    output[i] = r;
    output[pixels + i] = g;
    output[2 * pixels + i] = b;
}

int main()
{
    constexpr int W = 640;
    constexpr int H = 640;
    constexpr int N = W * H;

    // CPU 输入和输出
    std::vector<unsigned char> input(N * 3);
    std::vector<float> output(N * 3);
    std::vector<float> reference(N * 3);

    // 生成测试数据，并在 CPU 端计算参考结果
    for (int i = 0; i < N; ++i)
    {
        unsigned char b = static_cast<unsigned char>(i % 256);
        unsigned char g = static_cast<unsigned char>((i + 50) % 256);
        unsigned char r = static_cast<unsigned char>((i + 100) % 256);

        input[i * 3 + 0] = b;
        input[i * 3 + 1] = g;
        input[i * 3 + 2] = r;

        reference[i] = r / 255.0f;
        reference[N + i] = g / 255.0f;
        reference[2 * N + i] = b / 255.0f;
    }

    // GPU 显存指针
    unsigned char *d_input = nullptr;
    float *d_output = nullptr;

    // 分配 GPU 显存
    cudaMalloc(reinterpret_cast<void **>(&d_input), N * 3);
    cudaMalloc(reinterpret_cast<void **>(&d_output), N * 3 * sizeof(float));

    // CPU -> GPU
    cudaMemcpy(d_input, input.data(), N * 3, cudaMemcpyHostToDevice);

    // 启动 GPU Kernel
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    preprocess_kernel<<<blocks, threads>>>(d_input, d_output, W, H);

    // 检查执行是否成功
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess)
        err = cudaDeviceSynchronize();

    if (err != cudaSuccess)
    {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_input);
        cudaFree(d_output);
        return 1;
    }

    // GPU -> CPU
    cudaMemcpy(output.data(), d_output, N * 3 * sizeof(float), cudaMemcpyDeviceToHost);

    // GPU 与 CPU 结果逐元素比较
    float max_error = 0.0f;

    for (int i = 0; i < N * 3; ++i)
    {
        max_error = std::max(max_error, std::fabs(output[i] - reference[i]));
    }

    std::printf("Blocks: %d\n", blocks);
    std::printf("Threads per block: %d\n", threads);
    std::printf("Max error: %.9f\n", max_error);

    cudaFree(d_input);
    cudaFree(d_output);

    if (max_error > 1e-6f)
        return 1;

    std::printf("CUDA preprocess: PASS\n");
    return 0;
}
