#include <edge_ai/cuda_preprocess.hpp>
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
    const std::vector<cv::Size> sizes = {{640, 480}, {320, 240}, {853, 479}};

    try
    {
        for (const auto &sz : sizes)
        {
            cv::Mat img(sz.height, sz.width, CV_8UC3);
            cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(256));

            auto cpu = edge_ai::preprocess_yolo(img, TW, TH);

            const int rw = static_cast<int>(cpu.scale * sz.width);
            const int rh = static_cast<int>(cpu.scale * sz.height);
            const std::size_t in_bytes = img.total() * img.elemSize();
            const std::size_t out_bytes = cpu.tensor_data.size() * sizeof(float);

            unsigned char *device_src = nullptr;
            float *device_dst = nullptr;

            auto check = [](cudaError_t e)
            {
                if (e != cudaSuccess)
                    throw std::runtime_error(cudaGetErrorString(e));
            };

            check(cudaMalloc(reinterpret_cast<void **>(&device_src), in_bytes));
            check(cudaMalloc(reinterpret_cast<void **>(&device_dst), out_bytes));
            check(cudaMemcpy(device_src, img.data, in_bytes, cudaMemcpyHostToDevice));

            edge_ai::cuda_preprocess_launch(device_src, device_dst, sz.width, sz.height, rw, rh,
                                            cpu.pad_x, cpu.pad_y, nullptr);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());

            std::vector<float> gpu(cpu.tensor_data.size());
            check(cudaMemcpy(gpu.data(), device_dst, out_bytes, cudaMemcpyDeviceToHost));

            double max_error = 0.0;
            for (std::size_t i = 0; i < gpu.size(); ++i)
                max_error =
                    std::max(max_error, static_cast<double>(std::abs(gpu[i] - cpu.tensor_data[i])));

            std::cout << sz.width << 'x' << sz.height << " max_error=" << max_error << '\n';

            cudaFree(device_src);
            cudaFree(device_dst);

            if (max_error > 2.0 / 255.0 + 1e-7)
                return 1;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
