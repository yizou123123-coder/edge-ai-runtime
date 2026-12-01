#include <edge_ai/trt_engine.hpp>
#include <NvOnnxParser.h>

#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: trt_build <model.onnx>\n";
        return 2;
    }

    try
    {
        edge_ai::TrtLogger logger;

        // 创建 Builder：负责优化、构建 TensorRT 模型
        std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
        if (!builder)
        {
            throw std::runtime_error("Create builder failed");
        }

        // 创建网络定义：保存解析出来的网络结构
        std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
        if (!network)
        {
            throw std::runtime_error("Create network failed");
        }

        // 创建 ONNX Parser：读取 ONNX 并填充 Network
        std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
        if (!parser)
        {
            throw std::runtime_error("Create parser failed");
        }

        // 解析 ONNX 文件
        const bool ok =
            parser->parseFromFile(argv[1], static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));
        if (!ok)
        {
            for (int i = 0; i < parser->getNbErrors(); ++i)
            {
                std::cerr << parser->getError(i)->desc() << '\n';
            }
            throw std::runtime_error("ONNX parse failed");
        }

        std::cout << "ONNX parse OK\n";
        std::cout << "Layers: " << network->getNbLayers() << '\n';
        std::cout << "Inputs: " << network->getNbInputs() << '\n';
        std::cout << "Outputs: " << network->getNbOutputs() << '\n';

        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
