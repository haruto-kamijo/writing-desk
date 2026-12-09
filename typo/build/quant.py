import sys
from onnxruntime.quantization import quantize_dynamic, QuantType
for z in sys.argv[1:]:
    quantize_dynamic(f"m{z}.onnx", f"m{z}.q8.onnx", weight_type=QuantType.QInt8)
    print("q", z)
