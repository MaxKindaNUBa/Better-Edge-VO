"""Detection cache: run YOLO (+ the IoU tracker) once per sequence, replay it in every run.

The GPU detector is slightly nondeterministic, and with masking the tracker turns tiny mask
differences into very different trajectories (walking_xyz ATE 0.32 vs 0.46 m on identical
settings). Replaying cached detections makes runs repeatable, so configurations can be
compared with each other.

    build_cache(seq_dir, path)     detections of every frame -> one compressed .npz
    CachedDetector(path)           drop-in for Detector inside MovingObjectMask: returns the
                                   cached detections of the next frame on every call

Masks are stored bit-packed (full resolution); track ids are those the IoU tracker gave
during the caching pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .detector import Detection


def build_cache(seq_dir: Path, path: Path, mode: str = "coco") -> int:
    from ..common.dataset import RGBDSequence
    from ..common.preprocess import PrepConfig, prepare_frame
    from .detector import Detector, IoUTracker

    seq = RGBDSequence(seq_dir)
    det = Detector(mode)
    det.tracker = IoUTracker()
    prep = PrepConfig()
    frame_i, boxes, names, scores, priors, tids, has_mask, packed = [], [], [], [], [], [], [], []
    shape = None
    for i in range(len(seq)):
        raw = seq[i]
        frame = prepare_frame(raw, seq.camera, prep)
        shape = frame.rgb.shape[:2]
        for d in det(frame.rgb):
            frame_i.append(i)
            boxes.append(d.box)
            names.append(d.class_name)
            scores.append(d.score)
            priors.append(d.prior)
            tids.append(d.track_id)
            has_mask.append(d.mask is not None)
            packed.append(np.packbits(d.mask if d.mask is not None else np.zeros(shape, bool)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, n_frames=len(seq), shape=np.array(shape), timestamps=np.array([f[0] for f in seq.frames]),
        frame=np.array(frame_i, np.int32), box=np.array(boxes, np.int32).reshape(-1, 4),
        name=np.array(names, dtype=object).astype(str), score=np.array(scores, np.float32),
        prior=np.array(priors, np.float64),   # float32 would turn 0.7 into 0.69999 (edge budget)
        track_id=np.array(tids, np.int32),
        has_mask=np.array(has_mask, bool),
        masks=np.array(packed, np.uint8).reshape(len(packed), -1) if packed else np.zeros((0, 1), np.uint8))
    return len(frame_i)


class CachedDetector:
    """Replays a cache: the k-th call returns frame k's detections (frames must be fed in order
    from `start`)."""

    def __init__(self, path: Path, start: int = 0):
        z = np.load(path, allow_pickle=False)
        self.n_frames = int(z["n_frames"])
        self.shape = tuple(int(v) for v in z["shape"])
        self.timestamps = z["timestamps"]
        self._z = {k: z[k] for k in ("frame", "box", "name", "score", "prior", "track_id", "has_mask", "masks")}
        f = self._z["frame"]
        self._first = np.searchsorted(f, np.arange(self.n_frames + 1))
        self.i = start
        self.tracker = None   # interface compatibility (run_masked_dtvo resets it)

    def detections(self, i: int) -> list[Detection]:
        z, h, w = self._z, *self.shape
        out = []
        for k in range(self._first[i], self._first[i + 1]):
            m = np.unpackbits(z["masks"][k], count=h * w).reshape(h, w).astype(bool) if z["has_mask"][k] else None
            out.append(Detection(tuple(int(v) for v in z["box"][k]), str(z["name"][k]), float(z["score"][k]),
                                 m, float(z["prior"][k]), int(z["track_id"][k])))
        return out

    def __call__(self, bgr: np.ndarray) -> list[Detection]:
        dets = self.detections(self.i)
        self.i += 1
        return dets
