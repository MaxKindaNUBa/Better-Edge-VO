"""C++ forward z-buffer vs motion_check.predicted_depth (NumPy) on real frame pairs."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.common.preprocess import prepare_frame  # noqa: E402
from src.detection.motion_check import MotionCheck, _Ref  # noqa: E402
from src.dtvo.evaluation import load_groundtruth  # noqa: E402
from src.dtvo import tracking as tr  # noqa: E402
bad = tot = 0
for name in ["rgbd_bonn_crowd", "rgbd_dataset_freiburg3_walking_xyz"]:
    seq = RGBDSequence(rb.SEQ_DIRS[name])
    gt_t, gt_T = load_groundtruth(rb.SEQ_DIRS[name] / "groundtruth.txt")
    mc = MotionCheck()
    for i in range(10, 300, 20):
        a, b = prepare_frame(seq[i - 5], seq.camera).levels[1], prepare_frame(seq[i], seq.camera).levels[1]
        Ta, Tb = gt_T[np.searchsorted(gt_t, seq[i - 5].timestamp)], gt_T[np.searchsorted(gt_t, seq[i].timestamp)]
        ref = _Ref(np.where(a.valid, a.depth, 0.0).astype(np.float32), Ta, True)
        os.environ["DTVO_CPP"] = "0"; zp = mc.predicted_depth(ref, Tb, b)
        os.environ["DTVO_CPP"] = "1"; zc = mc.predicted_depth(ref, Tb, b)
        tot += 1; bad += not np.array_equal(zp, zc)
        if not np.array_equal(zp, zc) and tot <= 3:
            dif = zp != zc
            print(name, i, 'pixels differ', int(dif.sum()), 'of', zp.size, 'py>0', int((zp[dif] > 0).sum()), 'c>0', int((zc[dif] > 0).sum()),
                  'max abs', float(np.abs(zp - zc).max()))
print(f"frame pairs {tot}, not identical {bad}")
