"""Time detector modes on the CPU through src.detection.detector.Detector (warm, real frames)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.detection.detector import Detector, DetectorConfig  # noqa: E402
frames = [RGBDSequence(rb.SEQ_DIRS[s])[i].rgb for s in ("rgbd_bonn_crowd", "rgbd_dataset_freiburg3_walking_xyz")
          for i in range(0, 200, 4)]
for mode in sys.argv[1:]:
    d = Detector(mode, DetectorConfig(device="cpu"))
    for f in frames[:5]:
        d(f)
    t = time.perf_counter()
    n = sum(len(d(f)) for f in frames)
    print(f"{mode:16s} {1000 * (time.perf_counter() - t) / len(frames):6.1f} ms/frame  {n / len(frames):.2f} detections/frame", flush=True)
