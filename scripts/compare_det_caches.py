"""Compare two detection caches frame by frame on the benchmark sequences: maskable objects
(prior >= 0.3) matched by mask IoU >= 0.3 (greedy, same class); reports objects missed / extra
in B relative to A, mask IoU of the matches, and frames where B misses a person A sees.

    conda run -n 312ml python scripts/compare_det_caches.py MODE_A MODE_B
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import src.run_benchmark as rb  # noqa: E402
from src.detection.cache import CachedDetector  # noqa: E402

A, B = sys.argv[1], sys.argv[2]
tot = {"a": 0, "b": 0, "matched": 0, "miss": 0, "extra": 0, "pframes": 0, "pmiss_frames": 0}
ious = []
print(f"{'sequence':36s} {'objs A':>7s} {'objs B':>7s} {'missed':>7s} {'extra':>6s} {'mask IoU':>8s} {'person-miss frames':>19s}")
for name, sd in rb.SEQ_DIRS.items():
    ca, cb = CachedDetector(rb.cache_path(sd, A)), CachedDetector(rb.cache_path(sd, B))
    s = {"a": 0, "b": 0, "matched": 0, "miss": 0, "extra": 0, "pframes": 0, "pmiss_frames": 0}
    sious = []
    for i in range(ca.n_frames):
        da = [d for d in ca.detections(i) if d.prior >= 0.3 and d.mask is not None]
        db = [d for d in cb.detections(i) if d.prior >= 0.3 and d.mask is not None]
        s["a"] += len(da)
        s["b"] += len(db)
        used = set()
        person_missed = False
        for x in da:
            best, bj = 0.0, -1
            for j, y in enumerate(db):
                if j in used or y.class_name != x.class_name:
                    continue
                inter = np.logical_and(x.mask, y.mask).sum()
                iou = inter / max(np.logical_or(x.mask, y.mask).sum(), 1)
                if iou > best:
                    best, bj = iou, j
            if best >= 0.3:
                used.add(bj)
                s["matched"] += 1
                sious.append(best)
            else:
                s["miss"] += 1
                person_missed |= x.class_name == "person"
        s["extra"] += len(db) - len(used)
        if any(x.class_name == "person" for x in da):
            s["pframes"] += 1
            s["pmiss_frames"] += person_missed
    for k in tot:
        tot[k] += s[k]
    ious += sious
    short = name.replace("rgbd_dataset_freiburg", "fr").replace("rgbd_bonn_", "bonn_")
    print(f"{short:36s} {s['a']:7d} {s['b']:7d} {100 * s['miss'] / max(s['a'], 1):6.1f}% {100 * s['extra'] / max(s['b'], 1):5.1f}% "
          f"{np.mean(sious) if sious else float('nan'):8.3f} {s['pmiss_frames']:6d} / {s['pframes']:5d}")
print(f"{'ALL':36s} {tot['a']:7d} {tot['b']:7d} {100 * tot['miss'] / max(tot['a'], 1):6.1f}% "
      f"{100 * tot['extra'] / max(tot['b'], 1):5.1f}% {np.mean(ious):8.3f} {tot['pmiss_frames']:6d} / {tot['pframes']:5d} "
      f"({100 * tot['pmiss_frames'] / max(tot['pframes'], 1):.1f}% of frames with a person)")
