"""Check the C++ distance maps against OpenCV + np.gradient (the Python build_dt) on real frames."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.common.edges import EdgeConfig, detect_edges_pyramid  # noqa: E402
from src.common.preprocess import prepare_frame  # noqa: E402
from src.dtvo import tracking as tr  # noqa: E402
bad = tot = 0
for name in ["rgbd_bonn_crowd", "rgbd_dataset_freiburg1_desk"]:
    seq = RGBDSequence(rb.SEQ_DIRS[name])
    for i in range(0, 200, 25):
        f = prepare_frame(seq[i], seq.camera)
        ems = detect_edges_pyramid(f, EdgeConfig(min_high=25.0))
        py = [tr._dt_assemble(tr._dt_jobs(e, l, 8, tr._img_pool().submit), l, 8, False, False) for e, l in zip(ems, f.levels)]
        lv = [(e.mask.view(np.uint8), e.uv, tr.orientation_bin(tr.edge_orientation(l.gray, e.uv), 8), 8) for e, l in zip(ems, f.levels)]
        cc = tr._core.dt_pyramid(lv, 8)
        for p, c in zip(py, cc):
            for a, b in zip((p.dist, p.odist), c):
                tot += 1
                bad += not np.array_equal(a, b)
print(f"maps compared {tot}, not identical {bad}")
