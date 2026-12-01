# P7 A–D Benchmark Report

- Video: `/home/yizou/datasets/edge-ai-runtime/test.mp4`
- Shape: 1×3×640×640
- Warmup: 50; measured: 1000
- ORT configured threads: 12
- Source: unthrottled; queue: Blocking; display: disabled
- GPU memory: not measured (blank in CSV)

## 1. A–D summary (3-run mean / min / max)

| Config | Infer mean [min,max] ms | FPS mean [min,max] | GPU compute mean ms |
|---|---:|---:|---:|
| A ORT-CPU FP32 | 29.923 [29.639, 30.373] | 27.175 [27.014, 27.351] | N/A |
| B TensorRT FP32 | 3.852 [3.817, 3.885] | 123.266 [122.286, 124.425] | 2.109 |
| C TensorRT FP16 | 3.597 [3.529, 3.726] | 126.526 [122.471, 129.040] | 1.833 |
| D TensorRT INT8 | 3.754 [3.715, 3.797] | 98.458 [97.999, 99.348] | 2.032 |

## 2. Stage breakdown

| Config | Preprocess ms (%) | Infer ms (%) | Postprocess ms (%) |
|---|---:|---:|---:|
| A | 4.123 (11.6%) | 29.923 (84.2%) | 1.499 (4.2%) |
| B | 2.886 (35.7%) | 3.852 (47.6%) | 1.352 (16.7%) |
| C | 2.922 (37.1%) | 3.597 (45.6%) | 1.364 (17.3%) |
| D | 4.848 (49.0%) | 3.754 (37.9%) | 1.293 (13.1%) |

## 3. Repeatability

- A infer_mean_ms: spread 2.45% (PASS)
- A e2e_fps: spread 1.24% (PASS)
- B infer_mean_ms: spread 1.75% (PASS)
- B e2e_fps: spread 1.74% (PASS)
- C infer_mean_ms: spread 5.48% (PASS)
- C e2e_fps: spread 5.19% (PASS)
- D infer_mean_ms: spread 2.17% (PASS)
- D e2e_fps: spread 1.37% (PASS)

Notes: Stage percentages use the sum of three stage means, not total pipeline wall time. CUDA Events measure the device interval around enqueue only. GPU memory was not measured. Warmup frames are excluded from metrics.

## 6. Detection consistency

- Reference: ORT CPU FP32; frames: 478
- Same C++ preprocessing, postprocessing, confidence and NMS settings
- Matching: same class; descending reference confidence; greedy maximum IoU; candidate used at most once
- This measures detection agreement, not ground-truth mAP

| Config | IoU threshold | Agreement | Miss rate | False positive rate | Mean IoU | Mean score diff | Exact frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.5 | 100.00% | 0.00% | 0.00% | 1.0000 | 0.0000 | 100.00% |
| A | 0.9 | 100.00% | 0.00% | 0.00% | 1.0000 | 0.0000 | 100.00% |
| B | 0.5 | 99.65% | 0.00% | 0.70% | 0.9993 | 0.0009 | 99.16% |
| B | 0.9 | 99.65% | 0.00% | 0.70% | 0.9993 | 0.0009 | 99.16% |
| C | 0.5 | 99.30% | 0.00% | 1.38% | 0.9984 | 0.0017 | 98.33% |
| C | 0.9 | 99.30% | 0.00% | 1.38% | 0.9984 | 0.0017 | 98.33% |
| D | 0.5 | 92.21% | 9.81% | 5.68% | 0.9420 | 0.0954 | 82.85% |
| D | 0.9 | 79.68% | 22.07% | 18.50% | 0.9660 | 0.0868 | 72.18% |

### Acceptance

- B IoU≥0.9: 99.65%, target 99%: PASS
- C IoU≥0.9: 99.30%, target 98%: PASS
- D INT8: report measured value without a preset threshold

### Limitations

- Source video contains only 478 readable frames; the original 500-unique-frame requirement is not met.
- Detection agreement does not establish model accuracy.
- See `results/p7_mismatch_*` for mismatching frame IDs.
- Three visual comparisons are saved in `docs/img/`.

## 7. CUDA preprocessing: E versus C

- E = CUDA fused preprocessing + TensorRT FP16.
- C = CPU preprocessing + TensorRT FP16.
- Both use the same video, TensorRT engine, CPU postprocess and NMS.
- E preprocessing includes host-to-pinned copy, BGR H2D, CUDA kernel and stream synchronization.
- E inference includes TensorRT enqueue, output D2H and synchronization.
- Kernel-only time is measured separately with CUDA Events.

| Metric | C baseline | E CUDA |
|---|---:|---:|
| preprocess_ms | 2.922 | 1.895 |
| infer_mean_ms | 3.597 | 3.456 |
| postprocess_ms | 1.364 | 1.564 |
| e2e_fps | 126.526 | 146.322 |
| CUDA kernel only (ms) | N/A | 0.126 |

### Stage breakdown

| Stage | C | E |
|---|---:|---:|
| preprocess_ms | 37.1% | 27.4% |
| infer_mean_ms | 45.6% | 50.0% |
| postprocess_ms | 17.3% | 22.6% |

### Detection agreement with ORT FP32

- IoU >= 0.5: F1=99.30%; miss=0.00%; false-positive=1.38%; mean matched IoU=0.9984.
- IoU >= 0.9: F1=99.30%; miss=0.00%; false-positive=1.38%; mean matched IoU=0.9984.

- IoU >= 0.9 agreement >= 98%: PASS
- Preprocessing faster than C: PASS
- Kernel-only time excludes transfer and synchronization costs.
- Video contains 478 unique frames, not the requested 500.
- CUDA preprocessing currently synchronizes before TensorRT enqueue; this may limit potential overlap.
