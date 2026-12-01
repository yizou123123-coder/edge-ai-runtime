#!/usr/bin/env python3
import csv
import json
import os
import re
import statistics as st
import subprocess
from pathlib import Path

import cv2
from p7_benchmark import yaml_replace
from consistency import load_boxes, evaluate

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
VIDEO = Path.home() / "datasets/edge-ai-runtime/test.mp4"
ENGINE = ROOT / "build/cache/yolov8n_fp16.engine"
BINARY = ROOT / "build/x86-cuda-debug/edge_runtime"
RES.mkdir(exist_ok=True)

def mean(xs):
    return st.mean(xs)

def extract(log, pattern):
    m = re.search(pattern, log)
    if not m:
        raise RuntimeError(f"Missing metric: {pattern}")
    return float(m.group(1))

# Configuration: same video, thresholds and NMS as C.
config = (ROOT / "config/runtime.yaml").read_text()
updates = [
    ("source", "type", "video"),
    ("source", "video_path", json.dumps(str(VIDEO))),
    ("source", "target_fps", "0"),
    ("runtime", "queue_policy", "blocking"),
    ("model", "path", json.dumps(str(ENGINE))),
    ("display", "enabled", "false"),
    ("intra_op", "intra_op_threads", "12"),
    ("preprocess", "device", "cuda"),
]
for section, key, value in updates:
    config = yaml_replace(config, section, key, value)

CFG = RES / "p7_e_runtime.yaml"
CFG.write_text(config)

def execute(tag, warmup=None, measured=None, dump=None):
    env = os.environ.copy()
    for key in (
        "EDGE_P7_BENCH", "EDGE_P7_FRAMES",
        "EDGE_P7_WARMUP", "EDGE_P7_GPU_TIMES",
        "EDGE_P7_KERNEL_TIMES", "EDGE_DUMP_DETECTIONS",
        "EDGE_PREPROCESS_DEVICE",
    ):
        env.pop(key, None)

    kernel_file = RES / f"{tag}_kernel_ms.txt"
    kernel_file.unlink(missing_ok=True)
    env["EDGE_P7_KERNEL_TIMES"] = str(kernel_file)

    cmd = [str(BINARY), "--config", str(CFG)]
    if dump:
        cmd += ["--dump-detections", str(dump)]

    if measured is not None:
        env["EDGE_P7_BENCH"] = "1"
        env["EDGE_P7_FRAMES"] = str(warmup + measured)
        env["EDGE_P7_WARMUP"] = str(warmup)

    print("Running:", tag, flush=True)
    p = subprocess.run(
        cmd, cwd=ROOT, env=env,
        text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT
    )
    (RES / f"{tag}.log").write_text(p.stdout)

    if p.returncode:
        raise RuntimeError(
            f"{tag}: exit={p.returncode}; see results/{tag}.log"
        )

    if not kernel_file.exists():
        raise RuntimeError(f"Missing CUDA kernel timing: {kernel_file}")

    samples = [
        float(x) for x in kernel_file.read_text().splitlines()
        if x.strip()
    ]
    return p.stdout, samples

# 1. Smoke test before running the full workload.
log, kernel = execute("p7_e_smoke", 2, 20)
assert int(extract(log, r"\[P7_BENCH\] frames=(\d+)")) == 20
assert len(kernel) == 22
print("E smoke PASS; kernel mean:", mean(kernel[2:]), "ms")

# 2. Consistency: E vs existing ORT reference.
frame_file = ROOT / "data/consistency_frames.txt"
frame_ids = [
    int(x) for x in frame_file.read_text().splitlines()
    if x.strip()
]
if len(frame_ids) != 478:
    raise RuntimeError("Expected 478 unique reference frames")
if frame_ids != list(range(478)):
    raise RuntimeError("Unexpected frame manifest; check alignment")

ref_file = RES / "p7_detections_A.csv"
if not ref_file.exists():
    raise RuntimeError(f"Missing ORT reference: {ref_file}")

e_dump = RES / "p7_detections_E.csv"
log, kernel = execute("p7_e_consistency", dump=e_dump)
processed = int(extract(log, r"Frames processed:\s*(\d+)"))
assert processed == 478 and len(kernel) == 478

A = load_boxes(ref_file)
E = load_boxes(e_dump)
C = load_boxes(RES / "p7_detections_C.csv")

results = []
all_mismatch = set()

for threshold in (0.5, 0.9):
    result = evaluate(A, E, frame_ids, threshold)
    mismatches = result.pop("mismatches")
    all_mismatch.update(mismatches)

    suffix = "05" if threshold == 0.5 else "09"
    (RES / f"p7_mismatch_E_iou{suffix}.txt").write_text(
        "".join(f"{i}\n" for i in mismatches)
    )

    results.append(dict(
        config="E", reference="A_ORT_FP32",
        iou_threshold=threshold, frames=len(frame_ids),
        **result
    ))
    print(f"E agreement IoU>={threshold}: "
          f'{result["consistency_rate"]:.2%}')

# Append E to existing consistency results, without duplicating.
csv_path = RES / "p7_consistency.csv"
with csv_path.open(newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    old_rows = [r for r in reader if r["config"] != "E"]

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(old_rows + results)

# 3. Draw three comparison frames.
chosen = sorted(all_mismatch)[:3]
for fid in (0, 239, 477):
    if len(chosen) == 3:
        break
    if fid not in chosen:
        chosen.append(fid)

outdir = ROOT / "docs/img"
outdir.mkdir(parents=True, exist_ok=True)
capture = cv2.VideoCapture(str(VIDEO))

for fid in chosen:
    capture.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Cannot read video frame {fid}")

    panels = []
    for label, boxes in (("A", A), ("C", C), ("E", E)):
        panel = frame.copy()
        for d in boxes.get(fid, []):
            p1 = (round(d["x1"]), round(d["y1"]))
            p2 = (round(d["x2"]), round(d["y2"]))
            cv2.rectangle(panel, p1, p2, (0,255,0), 2)
            cv2.putText(
                panel, f'{d["class_id"]}:{d["score"]:.2f}',
                (p1[0], max(18, p1[1]-5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0,255,255), 1
            )
        cv2.putText(
            panel, f"{label} frame={fid}", (15,35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2
        )
        panels.append(panel)

    cv2.imwrite(
        str(outdir / f"p7_e_consistency_{fid:04d}.jpg"),
        cv2.hconcat(panels)
    )
capture.release()

# 4. Performance: three independent rounds.
rows = []
for round_number in range(1, 4):
    tag = f"p7_e_round{round_number}"
    log, kernel = execute(tag, 50, 1000)

    count = int(extract(
        log, r"\[P7_BENCH\] frames=(\d+)"
    ))
    if count != 1000 or len(kernel) != 1050:
        raise RuntimeError(
            f"{tag}: frames={count}, kernel_samples={len(kernel)}"
        )

    row = dict(
        config="E", round=round_number,
        preprocess_ms=extract(
            log, r"Preprocess Mean:\s*([\d.]+)"
        ),
        infer_mean_ms=extract(
            log, r"Inference Mean:\s*([\d.]+)"
        ),
        postprocess_ms=extract(
            log, r"Postprocess Mean:\s*([\d.]+)"
        ),
        e2e_fps=extract(log, r"e2e_fps=([\d.]+)"),
        kernel_ms=mean(kernel[50:])
    )
    rows.append(row)
    print("E round", round_number, row, flush=True)

with (RES / "p7_e.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

with (RES / "p7_ad.csv").open(newline="") as f:
    c_rows = [
        r for r in csv.DictReader(f)
        if r["config"] == "C"
    ]

if len(c_rows) != 3:
    raise RuntimeError("Expected three C baseline rounds")

metrics = (
    "preprocess_ms", "infer_mean_ms",
    "postprocess_ms", "e2e_fps"
)
c_avg = {k: mean(float(r[k]) for r in c_rows) for k in metrics}
e_avg = {k: mean(float(r[k]) for r in rows) for k in metrics}
e_kernel = mean(r["kernel_ms"] for r in rows)
agreement = next(
    r["consistency_rate"] for r in results
    if r["iou_threshold"] == 0.9
)

# 5. Append report.
report = ROOT / "docs/benchmark_report.md"
text = report.read_text()
heading = "## 7. CUDA preprocessing: E versus C"
if heading in text:
    text = text.split(heading)[0].rstrip()

lines = [
    "",
    heading, "",
    "- E = CUDA fused preprocessing + TensorRT FP16.",
    "- C = CPU preprocessing + TensorRT FP16.",
    "- Both use the same video, TensorRT engine, CPU postprocess and NMS.",
    "- E preprocessing includes host-to-pinned copy, BGR H2D, "
      "CUDA kernel and stream synchronization.",
    "- E inference includes TensorRT enqueue, output D2H and synchronization.",
    "- Kernel-only time is measured separately with CUDA Events.",
    "",
    "| Metric | C baseline | E CUDA |",
    "|---|---:|---:|",
]
for metric in metrics:
    lines.append(
        f"| {metric} | {c_avg[metric]:.3f} | {e_avg[metric]:.3f} |"
    )
lines += [
    f"| CUDA kernel only (ms) | N/A | {e_kernel:.3f} |",
    "",
    "### Stage breakdown",
    "",
    "| Stage | C | E |",
    "|---|---:|---:|",
]
for metric in metrics[:3]:
    c_total = sum(c_avg[k] for k in metrics[:3])
    e_total = sum(e_avg[k] for k in metrics[:3])
    lines.append(
        f"| {metric} | {c_avg[metric]/c_total:.1%} | "
        f"{e_avg[metric]/e_total:.1%} |"
    )

lines += [
    "",
    "### Detection agreement with ORT FP32",
    "",
]
for r in results:
    lines.append(
        f'- IoU >= {r["iou_threshold"]}: '
        f'F1={r["consistency_rate"]:.2%}; '
        f'miss={r["miss_rate"]:.2%}; '
        f'false-positive={r["false_positive_rate"]:.2%}; '
        f'mean matched IoU={r["mean_iou"]:.4f}.'
    )

lines += [
    "",
    f'- IoU >= 0.9 agreement >= 98%: '
    f'{"PASS" if agreement >= 0.98 else "FAIL"}',
    f'- Preprocessing faster than C: '
    f'{"PASS" if e_avg["preprocess_ms"] < c_avg["preprocess_ms"] else "FAIL"}',
    "- Kernel-only time excludes transfer and synchronization costs.",
    "- Video contains 478 unique frames, not the requested 500.",
    "- CUDA preprocessing currently synchronizes before TensorRT enqueue; "
      "this may limit potential overlap.",
    "",
]
report.write_text(text.rstrip() + "\n" + "\n".join(lines))

print("\n=== E FINAL ===")
for metric in metrics:
    print(f"{metric}: C={c_avg[metric]:.3f}, "
          f"E={e_avg[metric]:.3f}")
print(f"kernel_ms: {e_kernel:.3f}")
print(f"IoU>=0.9 agreement: {agreement:.2%}")
print("Consistency:", "PASS" if agreement >= 0.98 else "FAIL")
print("Preprocess:",
      "PASS" if e_avg["preprocess_ms"] < c_avg["preprocess_ms"]
      else "FAIL")
print("CSV:", RES / "p7_e.csv")
print("Report:", report)
