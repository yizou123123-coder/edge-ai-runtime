#!/usr/bin/env python3

import csv
import datetime
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p7_benchmark import yaml_replace

def iou(a, b):
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, a["x2"]-a["x1"]) * max(0.0, a["y2"]-a["y1"])
    area_b = max(0.0, b["x2"]-b["x1"]) * max(0.0, b["y2"]-b["y1"])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0

def greedy_match(refs, candidates, threshold):
    used = set()
    matches = []

    for ri in sorted(range(len(refs)), key=lambda i: -refs[i]["score"]):
        best_i = -1
        best_iou = -1.0

        for ci, candidate in enumerate(candidates):
            if ci in used or refs[ri]["class_id"] != candidate["class_id"]:
                continue

            overlap = iou(refs[ri], candidate)
            if overlap > best_iou:
                best_iou = overlap
                best_i = ci

        if best_i >= 0 and best_iou >= threshold:
            used.add(best_i)
            matches.append((ri, best_i, best_iou))

    return matches

def load_boxes(path):
    result = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            d = {
                "class_id": int(row["class_id"]),
                "score": float(row["score"]),
            }
            for k in ("x1", "y1", "x2", "y2"):
                d[k] = float(row[k])
            result[int(row["frame_id"])].append(d)
    return result

def evaluate(ref, cand, frame_ids, threshold):
    nr = nc = nm = exact = 0
    ious = []
    score_diffs = []
    mismatches = []

    for fid in frame_ids:
        a = ref.get(fid, [])
        b = cand.get(fid, [])
        matches = greedy_match(a, b, threshold)

        nr += len(a)
        nc += len(b)
        nm += len(matches)

        if len(matches) == len(a) == len(b):
            exact += 1
        else:
            mismatches.append(fid)

        for ri, ci, overlap in matches:
            ious.append(overlap)
            score_diffs.append(abs(a[ri]["score"] - b[ci]["score"]))

    return {
        "ref_boxes": nr,
        "candidate_boxes": nc,
        "matched": nm,
        "consistency_rate": 2*nm/(nr+nc) if nr+nc else 1.0,
        "miss_rate": (nr-nm)/nr if nr else 0.0,
        "false_positive_rate": (nc-nm)/nc if nc else 0.0,
        "mean_iou": statistics.mean(ious) if ious else 0.0,
        "mean_score_diff": statistics.mean(score_diffs) if score_diffs else 0.0,
        "exact_frame_rate": exact/len(frame_ids),
        "mismatches": mismatches,
    }

def draw_examples(video, boxes, frame_ids):
    import cv2

    output_dir = ROOT / "docs/img"
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video for drawing")

    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {fid}")

        panels = []
        for label in ("A", "B", "C", "D"):
            panel = image.copy()
            for d in boxes[label].get(fid, []):
                p1 = (round(d["x1"]), round(d["y1"]))
                p2 = (round(d["x2"]), round(d["y2"]))
                cv2.rectangle(panel, p1, p2, (0, 255, 0), 2)
                text = f'{d["class_id"]}:{d["score"]:.2f}'
                cv2.putText(
                    panel, text, (p1[0], max(18, p1[1]-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
                )
            cv2.putText(
                panel, f"{label}  frame={fid}",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 255), 2
            )
            panels.append(panel)

        outfile = output_dir / f"p7_consistency_{fid:04d}.jpg"
        if not cv2.imwrite(str(outfile), cv2.hconcat(panels)):
            raise RuntimeError(f"Cannot write {outfile}")
        print("IMAGE:", outfile)

    cap.release()

def main():
    results = ROOT / "results"
    data = ROOT / "data"
    results.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)

    video = Path.home() / "datasets/edge-ai-runtime/test.mp4"
    original = (ROOT / "config/runtime.yaml").read_text()
    binary = ROOT / "build/x86-cuda-debug/edge_runtime"

    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")

    frame_count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        frame_count += 1
    cap.release()

    if frame_count == 0:
        raise RuntimeError("Video has no readable frames")

    # 当前视频不足500帧，使用全部不同帧，不重复凑数
    frame_ids = list(range(frame_count))
    (data / "consistency_frames.txt").write_text(
        "".join(f"{i}\n" for i in frame_ids)
    )
    print(f"Fixed frames: {len(frame_ids)}")

    models = sorted((ROOT / "models").rglob("*yolov8n*.onnx"))
    if not models:
        models = sorted((ROOT / "models").rglob("*.onnx"))
    if not models:
        raise RuntimeError("ONNX model not found")

    cases = {
        "A": models[0],
        "B": ROOT / "build/cache/yolov8n_fp32.engine",
        "C": ROOT / "build/cache/yolov8n_fp16.engine",
        "D": ROOT / "build/cache/yolov8n_int8.engine",
    }

    all_boxes = {}

    for label, model in cases.items():
        if not model.exists():
            raise RuntimeError(f"Model missing: {model}")

        config = original
        for sec, key, val in [
            ("source", "type", "video"),
            ("source", "video_path", json.dumps(str(video))),
            ("source", "target_fps", "0"),
            ("runtime", "queue_policy", "blocking"),
            ("model", "path", json.dumps(str(model))),
            ("display", "enabled", "false"),
            ("intra_op", "intra_op_threads", "12"),
        ]:
            config = yaml_replace(config, sec, key, val)

        cfg_path = results / f"p7_consistency_{label}.yaml"
        dump_path = results / f"p7_detections_{label}.csv"
        log_path = results / f"p7_consistency_{label}.log"
        cfg_path.write_text(config)

        import os
        env = os.environ.copy()
        for k in (
            "EDGE_P7_BENCH", "EDGE_P7_FRAMES",
            "EDGE_P7_WARMUP", "EDGE_P7_GPU_TIMES",
            "EDGE_DUMP_DETECTIONS",
        ):
            env.pop(k, None)

        print(f"Running {label}: {model.name}", flush=True)
        p = subprocess.run(
            [
                str(binary), "--config", str(cfg_path),
                "--dump-detections", str(dump_path)
            ],
            cwd=ROOT, env=env,
            text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log_path.write_text(p.stdout)

        match = re.search(r"Frames processed:\s*(\d+)", p.stdout)
        count = int(match.group(1)) if match else -1

        if p.returncode != 0 or count != frame_count:
            raise RuntimeError(
                f"{label} failed: exit={p.returncode}, "
                f"frames={count}/{frame_count}; see {log_path}"
            )

        all_boxes[label] = load_boxes(dump_path)
        invalid = set(all_boxes[label]) - set(frame_ids)
        if invalid:
            raise RuntimeError(f"Unexpected frame IDs: {invalid}")
        print(f"  OK: {count} frames")

    rows = []
    all_mismatches = set()

    for label in ("A", "B", "C", "D"):
        for threshold in (0.5, 0.9):
            result = evaluate(
                all_boxes["A"], all_boxes[label],
                frame_ids, threshold
            )
            mismatches = result.pop("mismatches")
            tag = "05" if threshold == 0.5 else "09"

            (results / f"p7_mismatch_{label}_iou{tag}.txt").write_text(
                "".join(f"{i}\n" for i in mismatches)
            )

            if threshold == 0.9 and label != "A":
                all_mismatches.update(mismatches)

            rows.append({
                "config": label,
                "reference": "A_ORT_FP32",
                "iou_threshold": threshold,
                "frames": len(frame_ids),
                **result,
            })

    outfile = results / "p7_consistency.csv"
    with outfile.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    selected = sorted(all_mismatches)[:3]
    for fid in (0, frame_count//2, frame_count-1):
        if len(selected) == 3:
            break
        if fid not in selected:
            selected.append(fid)

    draw_examples(video, all_boxes, selected)

    report = ROOT / "docs/benchmark_report.md"
    old = report.read_text() if report.exists() else ""
    heading = "## 6. Detection consistency"
    if heading in old:
        old = old.split(heading)[0].rstrip() + "\n"

    lines = [
        "",
        heading,
        "",
        f"- Reference: ORT CPU FP32; frames: {len(frame_ids)}",
        "- Same C++ preprocessing, postprocessing, confidence and NMS settings",
        "- Matching: same class; descending reference confidence; "
        "greedy maximum IoU; candidate used at most once",
        "- This measures detection agreement, not ground-truth mAP",
        "",
        "| Config | IoU threshold | Agreement | Miss rate | "
        "False positive rate | Mean IoU | Mean score diff | Exact frames |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            f'| {r["config"]} | {r["iou_threshold"]:.1f} | '
            f'{r["consistency_rate"]:.2%} | '
            f'{r["miss_rate"]:.2%} | '
            f'{r["false_positive_rate"]:.2%} | '
            f'{r["mean_iou"]:.4f} | '
            f'{r["mean_score_diff"]:.4f} | '
            f'{r["exact_frame_rate"]:.2%} |'
        )

    lines += ["", "### Acceptance", ""]
    targets = {"B": 0.99, "C": 0.98}
    for label, target in targets.items():
        value = next(
            r["consistency_rate"] for r in rows
            if r["config"] == label and r["iou_threshold"] == 0.9
        )
        lines.append(
            f"- {label} IoU≥0.9: {value:.2%}, "
            f"target {target:.0%}: "
            f'{"PASS" if value >= target else "FAIL"}'
        )

    lines += [
        "- D INT8: report measured value without a preset threshold",
        "",
        "### Limitations",
        "",
        f"- Source video contains only {frame_count} readable frames; "
        "the original 500-unique-frame requirement is not met.",
        "- Detection agreement does not establish model accuracy.",
        "- See `results/p7_mismatch_*` for mismatching frame IDs.",
        "- Three visual comparisons are saved in `docs/img/`.",
        "",
    ]

    report.write_text(old.rstrip() + "\n" + "\n".join(lines))
    print("\nRESULT:", outfile)
    print("REPORT:", report)
    for r in rows:
        print(
            f'{r["config"]} IoU={r["iou_threshold"]:.1f}: '
            f'agreement={r["consistency_rate"]:.2%}, '
            f'exact_frames={r["exact_frame_rate"]:.2%}'
        )

if __name__ == "__main__":
    main()
