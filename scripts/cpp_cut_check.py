"""C++ object cut-out vs the Python cut_out on real detections (3 sequences, every 5th frame)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.common.edges import EdgeConfig, depth_discontinuities  # noqa: E402
from src.common.preprocess import prepare_frame  # noqa: E402
from src.detection.cache import CachedDetector  # noqa: E402
from src.detection import object_mask as om  # noqa: E402
n = bad = 0
for name in ["rgbd_bonn_crowd", "rgbd_dataset_freiburg3_walking_xyz", "rgbd_bonn_moving_obstructing_box"]:
    seq = RGBDSequence(rb.SEQ_DIRS[name]); det = CachedDetector(rb.cache_path(rb.SEQ_DIRS[name]))
    for i in range(0, 300):
        dets = det(None)
        if i % 5:
            continue
        f = prepare_frame(seq[i], seq.camera)
        disc = depth_discontinuities(f.full.depth, f.full.valid, EdgeConfig(min_high=25.0), 0)
        for d in dets:
            for refine in (True, False):
                a = om._cut_out_py(d, f.full, disc, refine=refine); b = om.cut_out(d, f.full, disc, refine=refine)
                n += 1
                ok = (np.array_equal(a.mask, b.mask) and a.source == b.source and a.z0 == b.z0
                      and a.depth_coverage == b.depth_coverage)
                if not ok and bad < 3:
                    print("diff", name, i, a.source, b.source, a.z0, b.z0, a.depth_coverage, b.depth_coverage,
                          int((a.mask ^ b.mask).sum()))
                bad += not ok
print("cut_out comparisons", n, "mismatches", bad)
