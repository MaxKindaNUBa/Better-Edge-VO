"""Where the main thread's time goes (prefetching on): wraps the steps of DTVO._process with
timers that count only main-thread time.

    conda run -n 312ml python scripts/main_thread_timing.py SEQ N [MODE|cached] [--mp]
"""
import collections
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.dtvo.local_mapping as lm  # noqa: E402
import src.dtvo.system as system  # noqa: E402
import src.run_benchmark as rb  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.detection import masking  # noqa: E402
from src.detection.cache import CachedDetector  # noqa: E402
from src.detection.motion_check import MotionCheck  # noqa: E402
from src.dtvo.pipeline import prefetched  # noqa: E402

acc = collections.Counter()
calls = collections.Counter()
MAIN = threading.main_thread()


def timed(name, fn):
    def wrap(*a, **k):
        if threading.current_thread() is not MAIN:
            return fn(*a, **k)
        t = time.perf_counter()
        calls[name] += 1
        try:
            return fn(*a, **k)
        finally:
            acc[name] += time.perf_counter() - t
    return wrap


system.DTVO._filter_edges = timed("filter_edges (remove masked edges)", system.DTVO._filter_edges)
system.build_dt_pyramid = timed("build_dt_pyramid", system.build_dt_pyramid)
system.block_dt_pyramid = timed("block_dt_pyramid", system.block_dt_pyramid)
system.track = timed("track", system.track)
system.Keyframe = type("KF", (lm.Keyframe,), {"__init__": timed("Keyframe() init", lm.Keyframe.__init__)})
lm.LocalMapper.add_keyframe = timed("mapper.add_keyframe", lm.LocalMapper.add_keyframe)
lm.Keyframe.rebuild_reference = timed("  rebuild_reference", lm.Keyframe.rebuild_reference)
lm.propagate_depth = timed("  propagate_depth", lm.propagate_depth)
masking.MovingObjectMask.__call__ = timed("masker call (layers)", masking.MovingObjectMask.__call__)
masking.MovingObjectMask.motion_update = timed("masker motion_update", masking.MovingObjectMask.motion_update)
masking.MovingObjectMask.commit = timed("masker commit", masking.MovingObjectMask.commit)
system.DTVO.process = timed("PROCESS total", system.DTVO.process)

seq_name, n = sys.argv[1], int(sys.argv[2])
rb._register_tiers()
rb._register_extra()
seq_dir = rb.SEQ_DIRS[seq_name]
seq = RGBDSequence(seq_dir)
cfg, mcfg, mkw = rb.build_configs(rb.CONFIGS["E15_icp0.3_grid4000"])
live = len(sys.argv) > 3   # third argument: live detector mode (e.g. coco_fast_int8)
mp_fe = "--mp" in sys.argv  # front end in worker processes (frontend_mp.py)
vo = system.DTVO(seq.camera, cfg)
if mp_fe:
    import functools
    from src.detection.detector import Detector, DetectorConfig
    from src.dtvo.frontend_mp import ProcessFrontend, SequenceSource
    masker = masking.MovingObjectMask(None, 0.3, cfg.edges, motion=MotionCheck(mcfg), **mkw)
    fac = (functools.partial(Detector, sys.argv[3], DetectorConfig(device="cpu")) if sys.argv[3] != "cached"
           else functools.partial(CachedDetector, rb.cache_path(seq_dir)))
    frames = ProcessFrontend(vo, SequenceSource(str(seq_dir), 0, n), masker, fac,
                             warmup=0 if sys.argv[3] == "cached" else 3)
else:
    if live:
        from src.detection.detector import Detector, DetectorConfig
        det = Detector(sys.argv[3], DetectorConfig(device="cpu"))
        for i in range(3):
            det(seq[i].rgb)
        det.tracker = type(det.tracker)()
    else:
        det = CachedDetector(rb.cache_path(seq_dir))
    masker = masking.MovingObjectMask(det, 0.3, cfg.edges, motion=MotionCheck(mcfg), **mkw)
    frames = prefetched(vo, [seq[i] for i in range(n)], masker)
t0 = time.perf_counter()
for inp in frames:
    vo.process(inp, masker)
wall = time.perf_counter() - t0
print(f"{n} frames, {1000 * wall / n:.1f} ms/frame wall")
for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
    print(f"  {k:40s} {1000 * v / n:6.1f} ms/frame  ({calls[k] / n:.2f} calls/frame, {1000 * v / max(calls[k], 1):.1f} ms/call)")
