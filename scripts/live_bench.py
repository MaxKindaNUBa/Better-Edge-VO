"""End-to-end speed with a live detector on the CPU (no cached detections): loading, preparation,
YOLO, masking, tracking and mapping, as a camera feed would run.

    conda run -n 312ml python scripts/live_bench.py SEQ N [--mode coco_fast|coco]
"""
import argparse
import sys
import hashlib
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("n", type=int)
ap.add_argument("--mode", default="coco_fast")
ap.add_argument("--mp", action="store_true", help="front end in worker processes (frontend_mp.py)")
ap.add_argument("--dump-dets", default=None, help="save each frame's detections (box, score) to this pickle")
a = ap.parse_args()

import os  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import src.run_benchmark as rb  # noqa: E402

if os.environ.get("DTVO_CV_THREADS"):
    cv2.setNumThreads(int(os.environ["DTVO_CV_THREADS"]))
from src.common.dataset import RGBDSequence  # noqa: E402
from src.detection.detector import Detector, DetectorConfig  # noqa: E402
from src.detection.masking import MovingObjectMask  # noqa: E402
from src.detection.motion_check import MotionCheck, MotionConfig  # noqa: E402
from src.dtvo.evaluation import evaluate, load_groundtruth  # noqa: E402
from src.dtvo.pipeline import prefetched  # noqa: E402
from src.dtvo.system import DTVO, best_masked_config  # noqa: E402

seq_dir = rb.SEQ_DIRS[a.seq]
seq = RGBDSequence(seq_dir)
cfg = best_masked_config()
vo = DTVO(seq.camera, cfg)
if a.mp:   # detector built and warmed up inside the detect process, before the timer
    import functools
    from src.dtvo.frontend_mp import ProcessFrontend, SequenceSource
    masker = MovingObjectMask(None, 0.3, cfg.edges, motion=MotionCheck(MotionConfig()))
    src = ProcessFrontend(vo, SequenceSource(str(seq_dir), 0, a.n), masker,
                          functools.partial(Detector, a.mode, DetectorConfig(device="cpu")))
else:
    det = Detector(a.mode, DetectorConfig(device="cpu"))
    masker = MovingObjectMask(det, 0.3, cfg.edges, motion=MotionCheck(MotionConfig()))
    for i in range(3):   # warm-up: model load / first inference / kernel compilation
        det(seq[i].rgb)
    det.tracker = type(det.tracker)()
    src = None


def _digest(inp):
    """md5 per part of a frame's input (detections, cut-out masks, edge split, frame, edges)."""
    def h(*arrs):
        m = hashlib.md5()
        for x in arrs:
            m.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
        return m.hexdigest()[:10]
    p = inp.pre
    sp = p["split"]
    return {"dets": h(*[(d.box, d.score, d.class_name, d.prior, d.track_id) for d in p["dets"]],
                      *[d.mask for d in p["dets"] if d.mask is not None]),
            "cut": h(*[(m.source, m.z0, m.depth_coverage) for m in p["masks"]], *[m.mask for m in p["masks"]]),
            "split": h(sp.object_map, sp.edge_object, sp.edges_per_object, sp.scene_tag, sp.n_edges),
            "frame": h(*[x for l in inp.frame.levels for x in (l.gray, l.depth, l.valid, l.inside)]),
            "edges": h(*[x for e in inp.edges for x in (e.mask, e.labels, e.uv, e.depth, e.label)])}


t = time.perf_counter()
busy = prep = detect = 0.0
dumped = []
stage_ms = {}
for inp in (src if src is not None else prefetched(vo, (seq[i] for i in range(a.n)), masker)):
    prep += inp.t_prepare + inp.t_edges
    for k, v in inp.pre["ms"].items():
        stage_ms[k] = stage_ms.get(k, 0.0) + v
    if a.dump_dets:
        dumped.append(_digest(inp))
    detect += inp.t_detect
    t0 = time.perf_counter()
    vo.process(inp, masker)
    busy += time.perf_counter() - t0
vo.finish()
if src is not None:
    src.close()
wall = time.perf_counter() - t
if a.dump_dets:
    import pickle
    with open(a.dump_dets, "wb") as fh:
        pickle.dump(dumped, fh)
stamps, poses = vo.trajectory()
gt_t, gt_T = load_groundtruth(seq_dir / "groundtruth.txt")
ate = evaluate(stamps, poses, gt_t, gt_T, fit_body="bonn" in a.seq).ate_rmse
print(f"{a.seq} {a.n} frames, live {a.mode} on CPU: {a.n / wall:.2f} fps ({1000 * wall / a.n:.0f} ms/frame)  "
      f"ATE {ate:.4f} m | detect {1000 * vo.times.get('edge filter', 0) / a.n:.0f} ms/frame (incl. masks)")
print(f"  per frame: prepare+edges thread {1000 * prep / a.n:.1f} ms | detect thread {1000 * detect / a.n:.1f} ms "
      f"| main thread {1000 * busy / a.n:.1f} ms (busy)")
print("  detect stage: " + "  ".join(f"{k} {v / a.n:.1f}" for k, v in stage_ms.items()) + " ms/frame")
