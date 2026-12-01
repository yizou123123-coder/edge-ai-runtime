#include <edge_ai/cuda_postprocess.hpp>

#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

constexpr int N = 8400;
constexpr int ROWS = 84;
constexpr float THRESHOLD = 0.25F;

using edge_ai::CudaCandidate;

void check(cudaError_t code, const char *message)
{
    if (code != cudaSuccess)
    {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(code));
    }
}

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// 设置指定候选框的几何属性和类别置信度
void set_candidate(std::vector<float> &tensor, int i, int class_id, float score, float w = 30.0F,
                   float h = 40.0F)
{
    tensor[0 * N + i] = 100.0F;
    tensor[1 * N + i] = 200.0F;
    tensor[2 * N + i] = w;
    tensor[3 * N + i] = h;

    tensor[(4 + class_id) * N + i] = score;
}

} // namespace

int main()
{
    float *device_output = nullptr;
    CudaCandidate *device_candidates = nullptr;
    int *device_count = nullptr;
    cudaStream_t stream = nullptr;

    auto cleanup = [&]()
    {
        if (stream)
            cudaStreamSynchronize(stream);

        if (device_output)
            cudaFree(device_output);

        if (device_candidates)
            cudaFree(device_candidates);

        if (device_count)
            cudaFree(device_count);

        if (stream)
            cudaStreamDestroy(stream);
    };

    try
    {
        check(cudaStreamCreate(&stream), "Create stream");

        check(cudaMalloc(&device_output, ROWS * N * sizeof(float)), "Allocate output tensor");

        check(cudaMalloc(&device_candidates, N * sizeof(CudaCandidate)), "Allocate candidates");

        check(cudaMalloc(&device_count, sizeof(int)), "Allocate counter");

        std::vector<float> tensor(ROWS * N, 0.0F);

        // 执行一次完整 GPU Decode
        auto run = [&]()
        {
            // H2D
            check(cudaMemcpyAsync(device_output, tensor.data(), tensor.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D tensor");

            // 调用我们自己编写的 Host Wrapper
            edge_ai::cuda_postprocess_launch(device_output, N, THRESHOLD, device_candidates,
                                             device_count, stream);

            // D2H：首先获取有效候选框数量
            int count = -1;

            check(
                cudaMemcpyAsync(&count, device_count, sizeof(int), cudaMemcpyDeviceToHost, stream),
                "D2H counter");

            check(cudaStreamSynchronize(stream), "Synchronize counter");

            require(count >= 0 && count <= N, "Invalid candidate count");

            std::vector<CudaCandidate> result(count);

            // D2H：只传输有效候选框
            if (count > 0)
            {
                check(cudaMemcpyAsync(result.data(), device_candidates,
                                      count * sizeof(CudaCandidate), cudaMemcpyDeviceToHost,
                                      stream),
                      "D2H candidates");

                check(cudaStreamSynchronize(stream), "Synchronize candidates");
            }

            // atomicAdd 的输出顺序不确定
            // 恢复原始候选框顺序
            std::sort(result.begin(), result.end(),
                      [](const CudaCandidate &a, const CudaCandidate &b)
                      { return a.candidate_id < b.candidate_id; });

            return result;
        };

        // =====================================
        // TEST 1：混合候选框
        // =====================================

        // 有效候选框：验证 Argmax
        set_candidate(tensor, 5, 3, 0.5F);
        tensor[(4 + 15) * N + 5] = 0.9F;

        // 无效：低置信度
        set_candidate(tensor, 20, 2, 0.1F);

        // 有效：两个类别分数相等
        set_candidate(tensor, 128, 7, 0.8F);
        tensor[(4 + 9) * N + 128] = 0.8F;

        // 无效：宽度为零
        set_candidate(tensor, 200, 10, 0.9F, 0.0F, 40.0F);

        // 无效：高度为负
        set_candidate(tensor, 300, 10, 0.9F, 30.0F, -1.0F);

        // 有效：置信度恰好等于阈值
        set_candidate(tensor, 6392, 20, 0.25F);

        // 有效：最后一个候选框
        set_candidate(tensor, 8399, 79, 0.95F);

        const auto result1 = run();

        require(result1.size() == 4, "Expected exactly four candidates");

        const int expected_ids[] = {5, 128, 6392, 8399};
        const int expected_classes[] = {15, 7, 20, 79};
        const float expected_scores[] = {0.9F, 0.8F, 0.25F, 0.95F};

        for (std::size_t i = 0; i < result1.size(); ++i)
        {
            const auto &c = result1[i];

            require(c.candidate_id == expected_ids[i], "Incorrect candidate ID");

            require(c.class_id == expected_classes[i], "Incorrect class ID");

            require(c.score == expected_scores[i], "Incorrect confidence score");

            require(c.cx == 100.0F && c.cy == 200.0F && c.w == 30.0F && c.h == 40.0F,
                    "Incorrect candidate coordinates");
        }

        std::cout << "[PASS] Argmax, filtering, tie-breaking, " << "coordinates and boundary\n";

        // =====================================
        // TEST 2：全部候选框无效
        // 同时验证跨帧计数器清零
        // =====================================

        std::fill(tensor.begin(), tensor.end(), 0.0F);

        const auto result2 = run();

        require(result2.empty(), "Counter reset or empty result failed");

        std::cout << "[PASS] Empty candidates and counter reset\n";

        // =====================================
        // TEST 3：全部 8400 个候选框有效
        // 验证并发写入及最大容量
        // =====================================

        for (int i = 0; i < N; ++i)
        {
            set_candidate(tensor, i, i % 80, 0.75F);
        }

        const auto result3 = run();

        require(result3.size() == N, "Full capacity count mismatch");

        for (int i = 0; i < N; ++i)
        {
            const auto &c = result3[i];

            require(c.candidate_id == i, "Missing or duplicated candidate");

            require(c.class_id == i % 80, "Incorrect class in full capacity test");

            require(c.score == 0.75F, "Incorrect score in full capacity test");

            require(c.cx == 100.0F && c.cy == 200.0F && c.w == 30.0F && c.h == 40.0F,
                    "Incorrect full capacity coordinates");
        }

        std::cout << "[PASS] Atomic compaction: 8400 candidates\n";

        // =====================================
        // TEST 4：满容量之后只保留一个候选框
        // =====================================

        std::fill(tensor.begin(), tensor.end(), 0.0F);

        set_candidate(tensor, 512, 25, 0.88F);

        const auto result4 = run();

        require(result4.size() == 1, "Repeated invocation count mismatch");

        require(result4[0].candidate_id == 512 && result4[0].class_id == 25 &&
                    result4[0].score == 0.88F,
                "Repeated invocation data mismatch");

        std::cout << "[PASS] Repeated invocation and buffer reuse\n";

        cleanup();

        std::cout << "[PASS] All CUDA postprocess tests passed\n";

        return 0;
    }
    catch (const std::exception &e)
    {
        cleanup();

        std::cerr << "[FAIL] " << e.what() << '\n';

        return 1;
    }
}
