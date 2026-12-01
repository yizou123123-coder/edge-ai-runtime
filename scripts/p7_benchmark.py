#!/usr/bin/env python3

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = RESULTS / "p7_logs"
BUILD = ROOT / "build/x86-cuda-debug"

FIELDS = [
    "config", "backend", "precision", "round",
    "infer_mean_ms", "infer_p50_ms", "infer_p99_ms",
    "gpu_compute_ms", "preprocess_ms", "postprocess_ms",
    "e2e_fps", "gpu_mem_mb", "git_commit", "gpu",
    "driver", "trt_version", "timestamp"
]

def run(*args):
    p = subprocess.run(args, text=True, capture_output=True)
    return p.stdout.strip()

def yaml_replace(text, section, key, value):
    lines = text.splitlines()
    header = f"{section}:"
    try:
        start = next(i for i, x in enumerate(lines) if x.strip() == header
                     and not x.startswith((" ", "\t")))
    except StopIteration:
        lines.extend([header, f"  {key}: {value}"])
        return "\n".join(lines) + "\n"

    end = start + 1
    while end < len(lines):
        x = lines[end]
        if x and not x.startswith((" ", "\t", "#")):
            break
        end += 1

    for i in range(start + 1, end):
        if re.match(rf"^\s+{re.escape(key)}\s*:", lines[i]):
            lines[i] = f"  {key}: {value}"
            return "\n".join(lines) + "\n"

    lines.insert(end, f"  {key}: {value}")
    return "\n".join(lines) + "\n"

def extract(text, pattern):
    m = re.search(pattern, text)
    if not m:
        raise RuntimeError(f"Missing benchmark metric: {pattern}")
    return float(m.group(1))

def avg(values):
    return statistics.mean(values)

def fmt(x):
    return f"{x:.3f}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--measure", type=int, default=1000)
    parser.add_argument("--ort-threads", type=int, default=12)
    args = parser.parse_args()

    if args.rounds < 1 or args.warmup < 0 or args.measure < 1:
        parser.error("Invalid benchmark rounds or frame counts")

    os.chdir(ROOT)
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)

    binary = BUILD / "edge_runtime"
    video = Path.home() / "datasets/edge-ai-runtime/test.mp4"
    engines = ROOT / "build/cache"

    candidates = sorted((ROOT / "models").rglob("*yolov8n*.onnx"))
    if not candidates:
        candidates = sorted((ROOT / "models").rglob("*.onnx"))

    if not candidates:
        raise RuntimeError("ONNX model not found in models/")
    if not binary.exists() or not video.exists():
        raise RuntimeError(f"Missing binary or video: {binary}, {video}")

    cases = [
        ("A", "ORT-CPU", "FP32", candidates[0]),
        ("B", "TensorRT", "FP32", engines / "yolov8n_fp32.engine"),
        ("C", "TensorRT", "FP16", engines / "yolov8n_fp16.engine"),
        ("D", "TensorRT", "INT8", engines / "yolov8n_int8.engine"),
    ]

    for _, _, _, path in cases:
        if not path.exists():
            raise RuntimeError(f"Missing model: {path}")

    original = (ROOT / "config/runtime.yaml").read_text()
    gpu_line = run(
        "nvidia-smi", "--query-gpu=name,driver_version",
        "--format=csv,noheader"
    ).splitlines()[0]
    gpu, driver = [x.strip() for x in gpu_line.rsplit(",", 1)]

    commit = run("git", "rev-parse", "HEAD")
    trt_ver = run(
        "dpkg-query", "-W", "-f=${Version}", "libnvinfer10"
    ) or "unknown"

    rows = []
    total = args.warmup + args.measure

    for label, backend, precision, model in cases:
        for n in range(1, args.rounds + 1):
            print(f"\n===== {label} {precision} round {n}/{args.rounds} =====",
                  flush=True)

            config = original
            updates = [
                ("source", "type", "video"),
                ("source", "video_path", json.dumps(str(video))),
                ("source", "target_fps", "0"),
                ("runtime", "queue_policy", "blocking"),
                ("model", "path", json.dumps(str(model))),
                ("display", "enabled", "false"),
                ("intra_op", "intra_op_threads", str(args.ort_threads)),
            ]

            for section, key, value in updates:
                config = yaml_replace(config, section, key, value)

            cfg = LOGS / f"{label}_{n}.yaml"
            cfg.write_text(config)

            gpu_log = LOGS / f"{label}_{n}_gpu.txt"
            gpu_log.unlink(missing_ok=True)

            env = os.environ.copy()
            env["EDGE_P7_BENCH"] = "1"
            env["EDGE_P7_FRAMES"] = str(total)
            env["EDGE_P7_WARMUP"] = str(args.warmup)

            if backend == "TensorRT":
                env["EDGE_P7_GPU_TIMES"] = str(gpu_log)
            else:
                env.pop("EDGE_P7_GPU_TIMES", None)

            p = subprocess.run(
                [str(binary), "--config", str(cfg)],
                text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, env=env
            )

            output = p.stdout
            (LOGS / f"{label}_{n}.log").write_text(output)

            if p.returncode:
                raise RuntimeError(
                    f"{label} round {n} failed, exit={p.returncode}. "
                    f"See {LOGS / f'{label}_{n}.log'}"
                )

            count = int(extract(
                output, r"\[P7_BENCH\] frames=(\d+)"
            ))
            if count != args.measure:
                raise RuntimeError(
                    f"Expected {args.measure} measured frames, got {count}"
                )

            def stage(name):
                return extract(
                    output, rf"{name} Mean:\s*([0-9.]+)"
                )

            infer = stage("Inference")
            pre = stage("Preprocess")
            post = stage("Postprocess")
            p50 = extract(output, r"Inference P50:\s*([0-9.]+)")
            p99 = extract(output, r"Inference P99:\s*([0-9.]+)")
            fps = extract(output, r"e2e_fps=([0-9.]+)")

            gpu_ms = ""
            if backend == "TensorRT":
                if not gpu_log.exists():
                    raise RuntimeError("Missing CUDA Event timing file")
                times = [
                    float(x) for x in gpu_log.read_text().splitlines()
                    if x.strip()
                ]
                if len(times) != total:
                    raise RuntimeError(
                        f"GPU samples mismatch: {len(times)} != {total}"
                    )
                gpu_ms = avg(times[args.warmup:])

            row = dict(
                config=label, backend=backend, precision=precision,
                round=n, infer_mean_ms=infer,
                infer_p50_ms=p50, infer_p99_ms=p99,
                gpu_compute_ms=gpu_ms,
                preprocess_ms=pre, postprocess_ms=post,
                e2e_fps=fps,
                gpu_mem_mb="",
                git_commit=commit, gpu=gpu, driver=driver,
                trt_version=trt_ver,
                timestamp=datetime.datetime.now().astimezone().isoformat()
            )
            rows.append(row)

            with (RESULTS / "p7_ad.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)

            print(
                f"OK: infer={infer:.3f} ms, "
                f"fps={fps:.2f}, "
                f"gpu_compute={gpu_ms if gpu_ms != '' else 'N/A'}",
                flush=True
            )

    report = [
        "# P7 A–D Benchmark Report",
        "",
        f"- Video: `{video}`",
        "- Shape: 1×3×640×640",
        f"- Warmup: {args.warmup}; measured: {args.measure}",
        f"- ORT configured threads: {args.ort_threads}",
        "- Source: unthrottled; queue: Blocking; display: disabled",
        "- GPU memory: not measured (blank in CSV)",
        "",
        "## 1. A–D summary (3-run mean / min / max)",
        "",
        "| Config | Infer mean [min,max] ms | FPS mean [min,max] | GPU compute mean ms |",
        "|---|---:|---:|---:|",
    ]

    for label, backend, precision, model in cases:
        group = [r for r in rows if r["config"] == label]
        lat = [r["infer_mean_ms"] for r in group]
        fps = [r["e2e_fps"] for r in group]
        gpu_times = [r["gpu_compute_ms"] for r in group
                     if r["gpu_compute_ms"] != ""]
        report.append(
            f"| {label} {backend} {precision} | "
            f"{fmt(avg(lat))} [{fmt(min(lat))}, {fmt(max(lat))}] | "
            f"{fmt(avg(fps))} [{fmt(min(fps))}, {fmt(max(fps))}] | "
            f"{fmt(avg(gpu_times)) if gpu_times else 'N/A'} |"
        )

    report += [
        "",
        "## 2. Stage breakdown",
        "",
        "| Config | Preprocess ms (%) | Infer ms (%) | Postprocess ms (%) |",
        "|---|---:|---:|---:|",
    ]

    for label, _, _, _ in cases:
        group = [r for r in rows if r["config"] == label]
        pre = avg([r["preprocess_ms"] for r in group])
        inf = avg([r["infer_mean_ms"] for r in group])
        post = avg([r["postprocess_ms"] for r in group])
        total_ms = pre + inf + post

        report.append(
            f"| {label} | {fmt(pre)} ({pre / total_ms:.1%}) | "
            f"{fmt(inf)} ({inf / total_ms:.1%}) | "
            f"{fmt(post)} ({post / total_ms:.1%}) |"
        )

    report += ["", "## 3. Repeatability", ""]

    for label, _, _, _ in cases:
        group = [r for r in rows if r["config"] == label]
        for metric in ("infer_mean_ms", "e2e_fps"):
            vals = [r[metric] for r in group]
            spread = (max(vals) - min(vals)) / avg(vals)
            report.append(
                f"- {label} {metric}: spread {spread:.2%} "
                f"({'PASS' if spread < 0.10 else 'CHECK'})"
            )

    report += [
        "",
        "Notes: Stage percentages use the sum of three stage means, "
        "not total pipeline wall time. CUDA Events measure the "
        "device interval around enqueue only. GPU memory was "
        "not measured. Warmup frames are excluded from metrics.",
        "",
    ]

    report_path = ROOT / "docs/benchmark_report.md"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n")

    print("\nDONE")
    print("CSV:", RESULTS / "p7_ad.csv")
    print("Report:", report_path)

if __name__ == "__main__":
    main()
