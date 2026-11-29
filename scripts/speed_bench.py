"""Speed / equivalence check: run a benchmark config on the start of a sequence (cached
detections, frames loaded up front so only the VO is timed) and report fps per stage.

    conda run -n 312ml python scripts/speed_bench.py SEQ N [--save OUT.npy] [--ref REF.npy]
        [--config NAME] [--no-prefetch] [--mp] [--profile] [--bg-lag K] [--busy WHAT]
    DTVO_CPP=0 ...   -> pure Python path (bit-identical to the frozen Python implementation)

--mp: front end in worker processes (frontend_mp.py; they load the frames themselves).
--busy openvino|torch|numpy|MODE: debug - keep that running in a background thread, to check
that results do not depend on what else runs (they must stay identical to --ref).

--ref compares the final poses with a saved run: identical, or how far they are apart, and the
ATE of both against ground truth.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("n", type=int)
ap.add_argument("--save", default=None)
ap.add_argument("--ref", default=None)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--config", default="E15_icp0.3_grid4000")
ap.add_argument("--no-prefetch", action="store_true")
ap.add_argument("--mp", action="store_true", help="front end in worker processes (frontend_mp.py)")
ap.add_argument("--load", default=None, help="debug: first load this ('torch', 'openvino', 'ultralytics' or a "
                "detector mode, which is also run on a few frames), to see whether it changes results")
ap.add_argument("--busy", default=None, help="debug: keep this detector mode running in a background thread")
ap.add_argument("--bg-lag", type=int, default=0, help="background mapping with this lag (0 = off)")
a = ap.parse_args()

import numpy as np  # noqa: E402

import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.detection.cache import CachedDetector  # noqa: E402
from src.detection.masking import MovingObjectMask  # noqa: E402
from src.detection.motion_check import MotionCheck  # noqa: E402
from src.dtvo.evaluation import evaluate, load_groundtruth  # noqa: E402
from src.dtvo.system import DTVO  # noqa: E402

if a.load in ("torch", "openvino", "ultralytics"):
    __import__(a.load)
elif a.load:
    from src.detection.detector import Detector, DetectorConfig
    _d = Detector(a.load, DetectorConfig(device="cpu"))
    for _ in range(3):
        _d(np.zeros((480, 640, 3), np.uint8))
if a.busy:
    import threading
    if a.busy == "torch":
        import torch
        _m = torch.randn(256, 256)
        _work = lambda: (_m @ _m).sigmoid()  # noqa: E731
    elif a.busy == "numpy":
        _m = np.random.rand(256, 256)
        _work = lambda: _m @ _m  # noqa: E731
    elif a.busy == "openvino":
        import openvino as ov
        from src.detection.detector import MODELS_DIR
        _cm = ov.Core().compile_model(str(next((MODELS_DIR / "yolo11n-seg_320_int8_openvino_model").glob("*.xml"))), "CPU")
        _x = np.zeros((1, 3, 320, 320), np.float32)
        _work = lambda: _cm(_x)  # noqa: E731
    else:
        from src.detection.detector import Detector, DetectorConfig
        _b = Detector(a.busy, DetectorConfig(device="cpu"))
        _img = np.zeros((480, 640, 3), np.uint8)
        _work = lambda: _b(_img)  # noqa: E731

    def _spin():
        while True:
            _work()
    threading.Thread(target=_spin, daemon=True).start()
rb._register_tiers()
rb._register_extra()
seq_dir = rb.SEQ_DIRS[a.seq]
seq = RGBDSequence(seq_dir)
spec = rb.CONFIGS[a.config]
cfg, mcfg, mkw = rb.build_configs(spec)
if a.bg_lag > 0:
    cfg.mapping.background, cfg.mapping.background_lag = True, a.bg_lag
masker = None
if spec.mask:
    masker = MovingObjectMask(CachedDetector(rb.cache_path(seq_dir)), 0.3, cfg.edges,
                              motion=MotionCheck(mcfg) if spec.motion else None, **mkw)
vo = DTVO(seq.camera, cfg)
frames = [seq[i] for i in range(a.n)] if not a.mp else None
fe = None
if a.mp:   # workers load the frames themselves; started (and warmed up) before the timer
    import functools
    from src.dtvo.frontend_mp import ProcessFrontend, SequenceSource
    fe = ProcessFrontend(vo, SequenceSource(str(seq_dir), 0, a.n), masker,
                         functools.partial(CachedDetector, rb.cache_path(seq_dir)) if masker else None, warmup=0)


def run():
    if a.no_prefetch:
        for f in frames:
            vo.process(f, masker)
        return
    from src.dtvo.pipeline import prefetched
    busy = 0.0
    for inp in (fe if fe is not None else prefetched(vo, frames, masker)):
        t0 = time.perf_counter()
        vo.process(inp, masker)
        busy += time.perf_counter() - t0
    run.main_busy = busy


t = time.perf_counter()
if a.profile:
    import cProfile
    import pstats
    pr = cProfile.Profile()
    pr.enable()
    run()
    pr.disable()
    pstats.Stats(pr).sort_stats("tottime").print_stats(25)
else:
    run()
vo.finish()
if fe is not None:
    fe.close()
wall = time.perf_counter() - t
stamps, poses = vo.trajectory()
P = np.array(poses)
gt_t, gt_T = load_groundtruth(seq_dir / "groundtruth.txt")
ate = evaluate(stamps, poses, gt_t, gt_T, fit_body="bonn" in a.seq).ate_rmse
print(f"{a.seq} {a.n} frames: {a.n / wall:.2f} fps ({1000 * wall / a.n:.0f} ms/frame)  ATE {ate:.4f} m | "
      + "  ".join(f"{k} {1000 * v / a.n:.0f}" for k, v in vo.times.items()))
if getattr(run, "main_busy", None):
    print(f"  main thread busy {1000 * run.main_busy / a.n:.0f} ms/frame of {1000 * wall / a.n:.0f} "
          f"(rest = waiting for the prefetcher)")
if a.save:
    np.save(a.save, P)
if a.ref:
    R = np.load(a.ref)
    same = R.shape == P.shape and np.array_equal(R, P)
    ate_ref = evaluate(stamps, list(R), gt_t, gt_T, fit_body="bonn" in a.seq).ate_rmse if R.shape == P.shape else float("nan")
    d = float(np.abs(R[:, :3, 3] - P[:, :3, 3]).max()) if R.shape == P.shape else float("nan")
    print(f"  vs ref: identical={same}  max position diff {100 * d:.2f} cm  ATE ref {ate_ref:.4f} m")
