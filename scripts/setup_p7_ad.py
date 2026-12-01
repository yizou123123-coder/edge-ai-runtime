from pathlib import Path
import shutil

changes = {}

def load(path):
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"Missing file: {p}")
    if p not in changes:
        changes[p] = p.read_text()
    return p

def replace(path, old, new):
    p = load(path)
    s = changes[p]
    if old not in s:
        raise RuntimeError(f"Anchor not found in {path}:\n{old[:120]}")
    if s.count(old) != 1:
        raise RuntimeError(f"Ambiguous anchor in {path}")
    changes[p] = s.replace(old, new, 1)

def add_include(path, header):
    p = load(path)
    if header not in changes[p]:
        changes[p] = header + "\n" + changes[p]

# 1. 视频 Benchmark 模式自动循环
p = "src/video_source.cpp"
add_include(p, "#include <cstdlib>")
replace(
    p,
    "if (!loop_video_)",
    'if (!loop_video_ && std::getenv("EDGE_P7_BENCH") == nullptr)'
)

# 2. Runtime Benchmark 帧数控制
p = "src/runtime.cpp"
add_include(p, "#include <cstdlib>")

replace(
    p,
    "    std::size_t processed_frames = 0;\n",
    """    std::size_t processed_frames = 0;
    const bool bench_mode = std::getenv("EDGE_P7_BENCH") != nullptr;
    const std::size_t bench_warmup = bench_mode
        ? std::stoull(std::getenv("EDGE_P7_WARMUP")) : 0;
    std::size_t bench_count = 0;
    std::chrono::steady_clock::time_point bench_start{};
    std::chrono::steady_clock::time_point bench_end{};
"""
)

replace(
    p,
    "            const auto process_start = std::chrono::steady_clock::now();",
    """            const auto process_start = std::chrono::steady_clock::now();
            if (bench_mode && processed_frames == bench_warmup)
                bench_start = process_start;"""
)

replace(
    p,
    "            detection_timings.push_back(timing);",
    """            if (!bench_mode || processed_frames >= bench_warmup)
                detection_timings.push_back(timing);"""
)

replace(
    p,
    "            const auto output_at = std::chrono::steady_clock::now();",
    """            const auto output_at = std::chrono::steady_clock::now();
            if (bench_mode && processed_frames >= bench_warmup)
            {
                ++bench_count;
                bench_end = output_at;
            }"""
)

replace(
    p,
    """    display_queue_.close();
    display_finished_.store(true);
}

void Runtime::capture_loop()""",
    """    if (bench_mode && bench_count > 0)
    {
        const double seconds =
            std::chrono::duration<double>(bench_end - bench_start).count();
        const double fps = static_cast<double>(bench_count) / seconds;
        Logger::info("[P7_BENCH] frames=" + std::to_string(bench_count)
                     + " e2e_fps=" + std::to_string(fps));
    }

    display_queue_.close();
    display_finished_.store(true);
}

void Runtime::capture_loop()"""
)

replace(
    p,
    "    std::uint64_t next_frame_id = 0;",
    """    std::uint64_t next_frame_id = 0;
    const char* bench_frames = std::getenv("EDGE_P7_FRAMES");
    const std::uint64_t bench_limit =
        bench_frames ? std::stoull(bench_frames) : 0;"""
)

replace(
    p,
    "while (!stop_requested_.load() && source_->read(raw_frame))",
    """while (!stop_requested_.load()
           && (bench_limit == 0 || next_frame_id < bench_limit)
           && source_->read(raw_frame))"""
)

# 3. TensorRT CUDA Event 设备计时（只在 Benchmark 模式启用）
p = "src/trt_engine.cpp"
for header in ["#include <fstream>", "#include <cstdlib>", "#include <vector>"]:
    add_include(p, header)

replace(
    p,
    """    constexpr std::size_t expected_elements = 1 * 3 * 640 * 640;""",
    """    struct GpuBenchTimer
    {
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        std::vector<float> samples;
        std::string path;
        bool enabled = false;

        GpuBenchTimer()
        {
            const char* p = std::getenv("EDGE_P7_GPU_TIMES");
            if (!p || !*p) return;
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
            if (!enabled) return;
            std::ofstream out(path);
            for (float ms : samples) out << ms << '\\\\n';
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
    };

    static thread_local GpuBenchTimer bench;
    constexpr std::size_t expected_elements = 1 * 3 * 640 * 640;"""
)

replace(
    p,
    """    // 6.提交TensorRT GPU推理任务
    if (!context_->enqueueV3(stream_))""",
    """    // CUDA Event 测量 enqueue 对应的设备执行区间
    if (bench.enabled && cudaEventRecord(bench.begin, stream_) != cudaSuccess)
        throw std::runtime_error("P7 event begin record failed");

    // 6.提交TensorRT GPU推理任务
    if (!context_->enqueueV3(stream_))"""
)

replace(
    p,
    """        throw std::runtime_error("TensorRT enqueueV3 failed");
    }

    // 7.""",
    """        throw std::runtime_error("TensorRT enqueueV3 failed");
    }

    if (bench.enabled && cudaEventRecord(bench.end, stream_) != cudaSuccess)
        throw std::runtime_error("P7 event end record failed");

    // 7."""
)

replace(
    p,
    """    return output;
}

TrtEngine::~TrtEngine()""",
    """    if (bench.enabled)
    {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, bench.begin, bench.end) != cudaSuccess)
            throw std::runtime_error("P7 CUDA Event timing failed");
        bench.samples.push_back(ms);
    }

    return output;
}

TrtEngine::~TrtEngine()"""
)

# 检查所有替换成功后再写入，保留备份
for path, content in changes.items():
    backup = path.with_name(path.name + ".p7bak")
    if not backup.exists():
        shutil.copy2(path, backup)

for path, content in changes.items():
    path.write_text(content)
    print("PATCHED", path)

print("P7 Benchmark mode installed.")
