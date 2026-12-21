"""ONNX 模型信息（维度 / dtype / 内嵌 metadata / sha256），只用 onnxruntime 读。"""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort


def onnx_info(path: Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到 ONNX：{p}")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
    inputs = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()]
    outputs = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]
    meta = dict(sess.get_modelmeta().custom_metadata_map)
    return {"inputs": inputs, "outputs": outputs, "metadata": meta}
