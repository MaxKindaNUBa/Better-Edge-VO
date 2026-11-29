"""INT8 post-training quantization of the CPU detector (YOLO11n-seg, 320 px, OpenVINO) with NNCF.

Calibration: frames from sequences that are NOT in the 12-sequence benchmark, preprocessed exactly
like Ultralytics' predict (letterbox to 320 x 320 with grey 114 padding, BGR -> RGB, / 255).
Settings as Ultralytics' own int8 export: MIXED preset, detection head (Sigmoid, head ops, DFL)
kept in floating point.

    conda run -n 312ml python scripts/quantize_yolo.py
-> models/yolo11n-seg_320_int8_openvino_model/
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import nncf  # noqa: E402
import numpy as np  # noqa: E402
import openvino as ov  # noqa: E402

from src.common.dataset import RGBDSequence  # noqa: E402

SZ = 320
SRC = ROOT / "models" / f"yolo11n-seg_{SZ}_openvino_model"
DST = ROOT / "models" / f"yolo11n-seg_{SZ}_int8_openvino_model"
CALIB = ["tum/rgbd_dataset_freiburg2_desk_with_person", "tum/rgbd_dataset_freiburg3_sitting_rpy",
         "tum/rgbd_dataset_freiburg3_sitting_static", "tum/rgbd_dataset_freiburg3_walking_rpy",
         "tum/rgbd_dataset_freiburg3_walking_static", "tum/rgbd_dataset_freiburg2_desk",
         "bonn/rgbd_bonn_balloon2", "bonn/rgbd_bonn_crowd2", "bonn/rgbd_bonn_person_tracking2",
         "bonn/rgbd_bonn_moving_nonobstructing_box", "bonn/rgbd_bonn_placing_obstructing_box",
         "bonn/rgbd_bonn_synchronous"]
PER_SEQ = 25


def letterbox(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    r = min(SZ / h, SZ / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (SZ - nh) // 2, (SZ - nw) // 2
    out = np.full((SZ, SZ, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0


def main():
    images = []
    for rel in CALIB:
        seq = RGBDSequence(ROOT / "datasets" / rel)
        for i in np.linspace(0, len(seq) - 1, PER_SEQ).astype(int):
            images.append(letterbox(seq[int(i)].rgb))
    print(f"calibration frames: {len(images)} from {len(CALIB)} sequences (none in the benchmark)")
    core = ov.Core()
    xml = next(SRC.glob("*.xml"))
    model = core.read_model(xml)
    ops = model.get_ordered_ops()
    sig = [op.get_friendly_name() for op in ops if op.get_type_name() == "Sigmoid"]
    head = sig[-1].split("/", 1)[0]
    ignored = nncf.IgnoredScope(names=[op.get_friendly_name() for op in ops
                                       if op.get_type_name() == "Sigmoid"
                                       or op.get_friendly_name().startswith((f"{head}/", f"{head}.dfl"))])
    q = nncf.quantize(model, nncf.Dataset(images), preset=nncf.QuantizationPreset.MIXED,
                      subset_size=len(images), ignored_scope=ignored)
    DST.mkdir(parents=True, exist_ok=True)
    ov.save_model(q, DST / xml.name, compress_to_fp16=False)
    shutil.copy(SRC / "metadata.yaml", DST / "metadata.yaml")
    print(f"saved {DST}")


if __name__ == "__main__":
    main()
