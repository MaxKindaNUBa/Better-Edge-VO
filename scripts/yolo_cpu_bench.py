"""YOLO11s-seg on the CPU: export (ONNX, OpenVINO) once, then time each runtime on real frames.

    conda run -n 312ml python scripts/yolo_cpu_bench.py [IMGSZ ...]
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT / "models")

import cv2  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402

MODEL = os.environ.get("YOLO_MODEL", "yolo11s-seg")
sizes = [int(a) for a in sys.argv[1:]] or [640]
seq = RGBDSequence(rb.SEQ_DIRS["rgbd_bonn_crowd"])
frames = [seq[i].rgb for i in range(0, 60, 2)]
for sz in sizes:
    exp = {}
    for fmt in ("onnx", "openvino"):
        out = Path(f"{MODEL}_{sz}.{ 'onnx' if fmt == 'onnx' else 'openvino'}")
        if fmt == "onnx":
            p = Path(f"{MODEL}.onnx")
            if not Path(f"{MODEL}_{sz}.onnx").exists():
                YOLO(f"{MODEL}.pt").export(format="onnx", imgsz=sz, dynamic=False, simplify=True)
                p.rename(f"{MODEL}_{sz}.onnx")
            exp[fmt] = f"{MODEL}_{sz}.onnx"
        else:
            if not Path(f"{MODEL}_{sz}_openvino_model").exists():
                YOLO(f"{MODEL}.pt").export(format="openvino", imgsz=sz)
                Path(f"{MODEL}_openvino_model").rename(f"{MODEL}_{sz}_openvino_model")
            exp[fmt] = f"{MODEL}_{sz}_openvino_model"
    for name, src in (("pytorch", f"{MODEL}.pt"), ("onnxruntime", exp["onnx"]), ("openvino", exp["openvino"])):
        m = YOLO(src, task="segment")
        for f in frames[:3]:
            m.predict(f, imgsz=sz, device="cpu", retina_masks=True, verbose=False)
        t = time.perf_counter()
        n = 0
        for f in frames:
            r = m.predict(f, imgsz=sz, device="cpu", retina_masks=True, verbose=False)[0]
            n += len(r.boxes) if r.boxes is not None else 0
        dt = (time.perf_counter() - t) / len(frames)
        sp = r.speed
        print(f"imgsz {sz} {name:12s} {1000 * dt:6.1f} ms/frame total  (pre {sp['preprocess']:.1f}  "
              f"infer {sp['inference']:.1f}  post {sp['postprocess']:.1f} ms)  {n / len(frames):.1f} dets/frame", flush=True)
