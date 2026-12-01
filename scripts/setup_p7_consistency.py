from pathlib import Path
import shutil

changes = {}

def patch(path, old, new):
    p = Path(path)
    s = changes.get(p, p.read_text())
    if s.count(old) != 1:
        raise RuntimeError(f"Cannot uniquely patch {path}: {old[:80]}")
    changes[p] = s.replace(old, new, 1)

def include(path, header):
    p = Path(path)
    s = changes.get(p, p.read_text())
    if header not in s:
        changes[p] = header + "\n" + s

runtime = "src/runtime.cpp"
main = "app/main.cpp"

if "EDGE_DUMP_DETECTIONS" in Path(runtime).read_text():
    raise SystemExit("Detection export already installed")

for h in ("#include <cstdlib>", "#include <fstream>", "#include <iomanip>"):
    include(runtime, h)

patch(
    runtime,
    "OnnxDetector detector(std::move(engine), confidence_threshold_, nms_iou_threshold_);",
    """OnnxDetector detector(std::move(engine), confidence_threshold_, nms_iou_threshold_);

        std::ofstream detection_dump;
        if (const char* path = std::getenv("EDGE_DUMP_DETECTIONS"))
        {
            detection_dump.open(path);
            if (!detection_dump)
                throw std::runtime_error("Cannot open detection dump");
            detection_dump << "frame_id,class_id,score,x1,y1,x2,y2\\n";
            detection_dump << std::setprecision(9);
        }"""
)

patch(
    runtime,
    "auto detections = detector.detect(frame.image, &timing);",
    """auto detections = detector.detect(frame.image, &timing);

            if (detection_dump.is_open())
            {
                for (const auto& d : detections)
                {
                    detection_dump
                        << frame.id << ',' << d.class_id << ','
                        << d.confidence << ','
                        << d.box.x << ',' << d.box.y << ','
                        << d.box.x + d.box.width << ','
                        << d.box.y + d.box.height << '\\n';
                }
            }"""
)

include(main, "#include <cstdlib>")

patch(
    main,
    'if (argc != 3 || std::string(argv[1]) != "--config")',
    '''if ((argc != 3 && argc != 5) ||
        std::string(argv[1]) != "--config" ||
        (argc == 5 && std::string(argv[3]) != "--dump-detections"))'''
)

patch(
    main,
    "edge_ai::RuntimeConfig config = edge_ai::load_config(argv[2]);",
    '''if (argc == 5 &&
                ::setenv("EDGE_DUMP_DETECTIONS", argv[4], 1) != 0)
                throw std::runtime_error("setenv failed");

            edge_ai::RuntimeConfig config = edge_ai::load_config(argv[2]);'''
)

# 所有锚点校验通过才写文件
for p, content in changes.items():
    backup = Path(str(p) + ".consistency.bak")
    if not backup.exists():
        shutil.copy2(p, backup)

for p, content in changes.items():
    p.write_text(content)
    print("PATCHED:", p)

print("Detection export installed.")
