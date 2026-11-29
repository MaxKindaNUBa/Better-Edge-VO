"""Check the C++ vertex/normal maps and depth downsampling against the NumPy code on real frames."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.common import preprocess as pp  # noqa: E402
from src.dtvo import tracking as tr  # noqa: E402
bad_v = bad_d = tot = 0
for name in ["rgbd_bonn_crowd", "rgbd_dataset_freiburg1_desk", "rgbd_dataset_freiburg3_walking_xyz"]:
    seq = RGBDSequence(rb.SEQ_DIRS[name])
    for i in range(0, 300, 30):
        f = pp.prepare_frame(seq[i], seq.camera)
        for l in f.levels:
            tot += 1
            V1, N1 = tr._vertex_normal_maps(l)
            c = l.camera
            V2, N2 = tr._core.vertex_normal_maps(l.depth, l.valid.view(np.uint8), c.fx, c.fy, c.cx, c.cy)
            bad_v += not (np.array_equal(V1, V2) and np.array_equal(N1, N2))
            d1, v1 = pp._downsample_depth_py(l.depth, l.valid)
            d2, v2 = tr._core.downsample_depth(l.depth, l.valid.view(np.uint8))
            bad_d += not (np.array_equal(d1, d2) and np.array_equal(v1, v2))
print(f"levels checked {tot}: vertex/normal maps not identical {bad_v}, depth downsampling not identical {bad_d}")
