"""Time the C++ distance maps of one frame (and the Python-side bin computation) in isolation."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.common.edges import EdgeConfig, detect_edges_pyramid  # noqa: E402
from src.common.preprocess import prepare_frame  # noqa: E402
from src.dtvo import tracking as tr  # noqa: E402
seq = RGBDSequence(rb.SEQ_DIRS["rgbd_dataset_freiburg3_walking_xyz"])
f = prepare_frame(seq[100], seq.camera)
ems = detect_edges_pyramid(f, EdgeConfig(min_high=25.0))
t = time.perf_counter()
for _ in range(20):
    lv = [(e.mask.view(np.uint8), e.uv, tr.orientation_bin(tr.edge_orientation(l.gray, e.uv), 8), 8) for e, l in zip(ems, f.levels)]
print(f"bins (python): {1000 * (time.perf_counter() - t) / 20:.2f} ms")
for th in (1, 2, 4, 8, 12):
    tr._core.dt_pyramid(lv, th)
    t = time.perf_counter()
    for _ in range(20):
        tr._core.dt_pyramid(lv, th)
    print(f"dt_pyramid threads={th}: {1000 * (time.perf_counter() - t) / 20:.2f} ms")
