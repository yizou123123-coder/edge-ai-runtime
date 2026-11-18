from pathlib import Path
from collections import Counter

import numpy as np
import onnx

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

# 输入和输出路径
model_path = Path("models/yolov8n.onnx")
calib_path = Path("build/p7_ref/calib_yolov8n.npy")
output_path = Path("models/yolov8n_int8_qdq.onnx")

# 读取模型输入名称和 Opset
model = onnx.load(str(model_path))
input_name = model.graph.input[0].name

opset = next(
    x.version for x in model.opset_import
    if x.domain in ("", "ai.onnx")
)

print("Input name:", input_name)
print("ONNX opset:", opset)


class YoloCalibrationReader(CalibrationDataReader):
    def __init__(self, data_path, input_name):
        # 使用内存映射，避免一次性复制全部数据
        self.data = np.load(data_path, mmap_mode="r")
        self.input_name = input_name
        self.index = 0

        assert self.data.ndim == 4
        assert self.data.shape[1:] == (3, 640, 640)

    def get_next(self):
        if self.index >= len(self.data):
            return None

        # 每次返回一张：[1, 3, 640, 640]
        sample = np.asarray(
            self.data[self.index:self.index + 1],
            dtype=np.float32
        )

        self.index += 1
        return {self.input_name: sample}

    def rewind(self):
        self.index = 0


reader = YoloCalibrationReader(calib_path, input_name)

print("Calibration samples:", len(reader.data))
print("Starting INT8 PTQ...")

quantize_static(
    model_input=str(model_path),
    model_output=str(output_path),
    calibration_data_reader=reader,

    # 显式 Q/DQ 量化格式
    quant_format=QuantFormat.QDQ,

    # 激活值和权重均使用有符号 INT8
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,

    # 使用样本统计数据范围，确定 Scale
    calibrate_method=CalibrationMethod.MinMax,

    # 第一版只量化卷积算子
    op_types_to_quantize=["Conv"],

    # Opset >= 13 时启用逐通道权重量化
    per_channel=(opset >= 13),

    # TensorRT INT8 需要对称量化
    extra_options={
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "QuantizeBias": False,
    },
)

# 检查量化后的计算图
quant_model = onnx.load(str(output_path))
onnx.checker.check_model(quant_model)

counts = Counter(node.op_type for node in quant_model.graph.node)

print("\nQuantization finished!")
print("Output:", output_path)
print("QuantizeLinear:", counts["QuantizeLinear"])
print("DequantizeLinear:", counts["DequantizeLinear"])
print("Conv:", counts["Conv"])
print("ONNX check: PASS")
