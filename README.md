# ARM Linux Edge AI Real-time Inference Runtime

A C++17 real-time edge AI inference runtime targeting
ARM64 Linux and NVIDIA GPU platforms.

## Overview

This project implements an extensible edge AI runtime with
asynchronous video acquisition, configurable queue policies,
multiple inference backends, custom CUDA kernels, and
end-to-end performance monitoring.

## Features

- C++17, Linux, CMake and RAII resource management
- Multi-threaded producer-consumer pipeline
- Video file and live camera input
- Blocking, DropOldest and LatestFrame queue policies
- ONNX Runtime CPU and TensorRT GPU backends
- YOLOv8n object detection
- FP32, FP16 and INT8 evaluation
- Fused CUDA preprocessing kernel
- CUDA Graph inference optimization
- GPU candidate decoding and compaction
- ARM64 cross-compilation and deployment
- YAML-based runtime configuration
- Latency percentiles and deadline miss monitoring
- Unit tests, ASan, TSan and CI infrastructure

## Architecture

```mermaid
flowchart TD
    V[VideoSource] --> C[Capture Thread]
    A[CameraSource] --> C
    C --> Q[Frame Queue]
    Q --> P[Processing Thread]
    P --> D[Detector]
    D --> E{Inference Backend}
    E --> O[ONNX Runtime CPU]
    E --> T[TensorRT GPU]
    O --> N[CPU Postprocessing]
    T --> G[Optional CUDA Decode]
    G --> N
    N --> R[Detection Results]
    R --> S[Display Queue]
    S --> M[Main Thread GUI]
```

## CUDA Inference Pipeline

```text
Host BGR Image
    |
    H2D Transfer
    |
    Fused CUDA Preprocessing
    |  Resize / Letterbox / RGB / Normalize / CHW
    |
    TensorRT Inference + CUDA Graph
    |
    CUDA Candidate Decode
    |  Argmax / Threshold / Compaction
    |
    Compact D2H Transfer
    |
    CPU NMS and Coordinate Restoration
    |
    Final Detections
```

## Performance

GPU benchmark environment:

- NVIDIA GeForce RTX 5060
- CUDA 13.2
- TensorRT 10.16
- YOLOv8n FP16
- Release build

### GPU Decode Optimization

| Metric | CPU Decode | GPU Decode |
|---|---:|---:|
| End-to-end throughput | 278.87 FPS | 367.04 FPS |
| Inference + postprocessing | 1.823 ms | 0.801 ms |
| Average D2H payload per frame | 2.82 MB | ~292 B |

- Throughput improvement: **31.62%**
- Inference and postprocessing latency reduction: **56.08%**
- D2H payload reduction: **approximately 99.99%**
- Byte-identical detection CSV results across 478 frames
- Zero dropped frames in the correctness comparison

These results compare CPU and GPU decoding under the
same TensorRT FP16 inference configuration.

See [GPU Decode Optimization Report](docs/p7-7-p4.md)
for methodology and detailed experimental results.

## Detection Results

![Detection result](docs/img/p7_e_consistency_0052.jpg)

## Project Structure

```text
edge-ai-runtime/
├── app/          Application entry point
├── include/      Public interfaces and data structures
├── src/          Runtime and inference implementations
├── config/       YAML runtime configurations
├── tests/        Unit and CUDA tests
├── scripts/      Benchmark and validation scripts
├── tools/        TensorRT engine construction tools
├── cmake/        Cross-compilation configuration
├── docker/       Container configuration
├── docs/         Engineering documentation
└── results/      Experimental results
```

## Dependencies

- Ubuntu Linux
- C++17-compatible compiler
- CMake 3.28+
- OpenCV
- yaml-cpp
- ONNX Runtime
- CUDA and TensorRT (optional GPU backend)

## Build and Run

Run commands from the repository root.

Model weights, generated TensorRT engines and test videos
are not included in the repository.

Prepare a compatible YOLOv8n ONNX model at
`models/yolov8n.onnx` and a test video at `data/test.mp4`,
or modify the paths in the YAML configuration.

### ONNX Runtime CPU

Configure ONNXRUNTIME_ROOT according to your installation.

```bash
cmake --preset x86-release \
    -DEDGE_ENABLE_TENSORRT=OFF

cmake --build --preset x86-release -j$(nproc)

./build/release/edge_runtime \
    --config config/runtime_ort.yaml
```

### TensorRT GPU

Install a compatible CUDA Toolkit and TensorRT SDK.

Build the FP16 engine:

```bash
mkdir -p build/cache

trtexec \
    --onnx=models/yolov8n.onnx \
    --fp16 \
    --saveEngine=build/cache/yolov8n_fp16.engine \
    --skipInference
```

Build and run:

```bash
cmake --preset x86-cuda-release

cmake --build --preset x86-cuda-release -j$(nproc)

./build/x86-cuda-release/edge_runtime \
    --config config/runtime_trt.yaml
```

### ARM64 Linux

The project provides an ARM64 cross-compilation toolchain
and CMake preset.

Configure the target sysroot and ARM64 dependencies before
building.

```bash
cmake --preset arm64-release \
    -DEDGE_ENABLE_TENSORRT=OFF

cmake --build --preset arm64-release -j$(nproc)
```

## Testing

```bash
ctest --test-dir build/release --output-on-failure
```

CUDA-enabled tests:

```bash
ctest --test-dir build/x86-cuda-release --output-on-failure
```

## Documentation

- [Benchmark Report](docs/benchmark_report.md)
- [P7-5 Consistency Evaluation](docs/P7-5.md)
- [P7-6 CUDA Optimization](docs/p7-6.md)
- [P7-7 GPU Decode Optimization](docs/p7-7-p4.md)

## Project Status

Core runtime development, ARM Linux deployment,
multi-backend inference and P7 GPU optimization completed.
