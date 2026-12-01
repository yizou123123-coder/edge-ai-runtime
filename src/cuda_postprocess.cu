#include <edge_ai/cuda_postprocess.hpp>
#include <cuda_runtime.h>

#include <stdexcept>

namespace edge_ai
{
__global__ void decode_candidates(const float *output, int num_candidates,
                                  float confidence_threshold, CudaCandidate *candidates,
                                  int *candidate_count)
{
    // 线程全局索引
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    // 越界检查
    if (i >= num_candidates)
        return;

    // 初始化最大置信度和对应类别
    float max_score = 0.0F;
    int best_class = -1;

    // 遍历类别，寻找最大置信度
    constexpr int num_classes = 80;
    for (size_t c = 0; c < num_classes; ++c)
    {
        const float score = output[(4 + c) * num_candidates + i];
        if (score > max_score)
        {
            max_score = score;
            best_class = c;
        }
    }

    // 置信度过滤
    if (max_score < confidence_threshold)
    {
        return;
    }

    // 读取候选框坐标
    const float cx = output[num_candidates * 0 + i];
    const float cy = output[num_candidates * 1 + i];
    const float w = output[num_candidates * 2 + i];
    const float h = output[num_candidates * 3 + i];

    // 检查候选框宽高是否有效
    if (w <= 0 || h <= 0)
    {
        return;
    }

    // 获取唯一的输出位置，剩下的线程都有的私有变量
    const int pos = atomicAdd(candidate_count, 1);

    // 写入候选框数据
    candidates[pos].cx = cx;
    candidates[pos].cy = cy;
    candidates[pos].w = w;
    candidates[pos].h = h;
    candidates[pos].score = max_score;
    candidates[pos].class_id = best_class;
    candidates[pos].candidate_id = i;
}

void cuda_postprocess_launch(const float *output, int num_candidates, float confidence_threshold,
                             CudaCandidate *candidates, int *candidate_count, cudaStream_t stream)
{
    // 配置 Grid 和 Block
    constexpr int block_size = 256;
    dim3 block(block_size);
    dim3 grid((num_candidates + block_size - 1) / block_size);

    // 清零 GPU 计数器
    cudaError_t error_code = cudaMemsetAsync(candidate_count, 0, sizeof(int), stream);
    if (error_code != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(error_code));
    }

    // 启动 CUDA Kernel
    decode_candidates<<<grid, block, 0, stream>>>(output, num_candidates, confidence_threshold,
                                                  candidates, candidate_count);

    // 检查 CUDA Kernel 启动状态（launch）
    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(launch_error));
    }
}

} // namespace edge_ai
