"""Parity check of the C++ tracker: every track() call runs in both Python and C++ on the
same inputs (the run continues with the Python result), and the differences are reported.

    conda run -n 312ml python scripts/cpp_parity.py SEQ N
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import src.dtvo.system as system  # noqa: E402
import src.dtvo.tracking as tr  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.detection.cache import CachedDetector  # noqa: E402
from src.detection.masking import MovingObjectMask  # noqa: E402
from src.detection.motion_check import MotionCheck  # noqa: E402

seq_name, n = sys.argv[1], int(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else "track"
rows = []
maprows = []


def both(ref_levels, dts, hyps, cfg):
    py = tr._track_py(ref_levels, dts, hyps, cfg)
    c = tr._cpp_result(tr._core.track([tr._cpp_ref(r) for r in ref_levels], [tr._cpp_dt(d) for d in dts],
                                      list(hyps.items()), tr._cpp_cfg(cfg)))
    rows.append((np.abs(py.T_cr - c.T_cr).max(), abs(py.energy - c.energy), abs(py.inlier_ratio - c.inlier_ratio),
                 py.hypothesis == c.hypothesis, py.lost == c.lost))
    return py


if mode == "track":
    system.track = both
else:   # mapping: Python window step on a deep copy, C++ on the real mapper, compared
    import copy
    from src.dtvo import local_mapping as lm
    real_add = lm.LocalMapper.add_keyframe

    def add_both(self, kf):
        twin = copy.deepcopy((self, kf))
        tm, tk = twin
        tm._cpp_supported = lambda: False
        real_add(tm, tk)
        real_add(self, kf)
        dp = max(float(np.abs(a.T_wk - b.T_wk).max()) for a, b in zip(self.window, tm.window))
        dd = max(float(np.abs(a.idepth - b.idepth).max()) for a, b in zip(self.window, tm.window))
        dh = 0.0 if (self.prior is None) != (tm.prior is None) or self.prior is None else \
            float(np.abs(self.prior["H"] - tm.prior["H"]).max() / max(np.abs(tm.prior["H"]).max(), 1e-12))
        maprows.append((dp, dd, dh, self.last_rejected == tm.last_rejected, (self.prior is None) == (tm.prior is None)))
    lm.LocalMapper.add_keyframe = add_both
rb._register_tiers()
rb._register_extra()
seq_dir = rb.SEQ_DIRS[seq_name]
seq = RGBDSequence(seq_dir)
spec = rb.CONFIGS["E15_icp0.3_grid4000"]
cfg, mcfg, mkw = rb.build_configs(spec)
masker = MovingObjectMask(CachedDetector(rb.cache_path(seq_dir)), 0.3, cfg.edges, motion=MotionCheck(mcfg), **mkw)
vo = system.DTVO(seq.camera, cfg)
for i in range(n):
    vo.process(seq[i], masker)
if mode != "track":
    m = np.array([r[:3] for r in maprows])
    print(f"{len(maprows)} keyframes: pose diff max {m[:, 0].max():.2e} (median {np.median(m[:, 0]):.2e}), "
          f"inverse-depth diff max {m[:, 1].max():.2e}, prior H rel. diff max {m[:, 2].max():.2e}, "
          f"same accept/undo {sum(r[3] for r in maprows)}/{len(maprows)}, same prior presence {sum(r[4] for r in maprows)}/{len(maprows)}")
    sys.exit()
d = np.array([r[0] for r in rows])
print(f"{len(rows)} track calls: pose diff median {np.median(d):.2e}, 99% {np.percentile(d, 99):.2e}, max {d.max():.2e}")
print(f"  energy diff max {max(r[1] for r in rows):.2e}, ratio diff max {max(r[2] for r in rows):.2e}, "
      f"same hypothesis {sum(r[3] for r in rows)}/{len(rows)}, same lost flag {sum(r[4] for r in rows)}/{len(rows)}")
big = [(k, r[0]) for k, r in enumerate(rows) if r[0] > 1e-6]
print(f"  calls with pose diff > 1e-6: {len(big)}  {big[:10]}")
