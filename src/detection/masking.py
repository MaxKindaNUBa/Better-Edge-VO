"""Boxes 3-4 (+ step 8) as an edge filter for DTVO: leave out the edges of objects that move.

    detect (YOLO-seg) -> cut out with depth (box 3) -> split edges (box 4)
    -> every detection with P(moving) >= min_prior is masked: its edges never reach the DT
       map or a keyframe

Without a motion check P(moving) is the class prior, so a parked chair is masked like a
walking person. With one (motion_check.py, step 8) P(moving) starts at the prior and is
updated per tracked object from the depth change, and moving regions no detection covers
are masked too. Two calls per frame from DTVO.process:

    __call__(frame, edges)            first pass: the verdicts so far (+ last frame's blobs)
    motion_update(frame, T_wc, ok)    after tracking with them: depth check with that pose;
                                      returns new layers if the verdict changed (DTVO then
                                      tracks again), else None
    commit(frame, T_wc, ok)           the frame's final pose -> future reference

Layers are one (mask, P(moving)) per masked object, so DTVO's edge budget can give the least
likely movers back when too few edges remain. After each call it holds that frame's
detections, masks and edge split for logging and the video (layer_det[j] = index into dets
of layer j, -1 for a depth blob; matching FrameDebug.kept_layers).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..common.edges import EdgeConfig, EdgeMap, depth_discontinuities
from ..common.preprocess import PreparedFrame
from .associate import EdgeSplit, split_edges
from .detector import Detection, Detector
from .motion_check import MotionCheck, MotionResult
from .object_mask import MaskConfig, ObjectMask, cut_out
from .priors import SUSPECT_THRESHOLD, is_suspect


class MovingObjectMask:
    def __init__(self, detector: Detector, min_prior: float = SUSPECT_THRESHOLD,
                 edges: EdgeConfig = EdgeConfig(), mask: MaskConfig = MaskConfig(),
                 motion: MotionCheck | None = None, retrack_min_edges: int = 300,
                 bridge_frames: int = 0):
        self.detector, self.min_prior = detector, min_prior
        self.ecfg, self.mcfg = edges, mask
        self.motion = motion
        self.retrack_min_edges = retrack_min_edges   # verdict change must move this many edges
        # B9 (CFP-SLAM / DOT-style mask propagation, not in DTVO): a masked object the detector
        # misses for a few frames keeps its last mask, shifted by its box motion, for up to
        # bridge_frames frames (0 = off). Layer index -2 in layer_det.
        self.bridge_frames = bridge_frames
        self._seen: dict[int, dict] = {}            # track id -> last masked mask, box centre, velocity, p
        self.bridged: list[tuple[np.ndarray, float]] = []
        # last frame
        self.dets: list[Detection] = []
        self.masks: list[ObjectMask] = []
        self.masked: list[bool] = []
        self.p_moving: list[float] = []
        self.blobs: np.ndarray | None = None          # full-res mask of the masked depth blobs
        self.split: EdgeSplit | None = None
        self.layer_det: list[int] = []
        self.retracked = False
        self._base_logodds = None
        self.motion_res = MotionResult()
        self.ms: dict[str, float] = {}
        self._edges: EdgeMap | None = None

    def _layers(self) -> list[tuple[np.ndarray, float]]:
        self.p_moving = [d.prior if self.motion is None else self.motion.p_moving(d.track_id, d.prior)
                         for d in self.dets]
        self.masked = [p >= self.min_prior for p in self.p_moving]
        self.layer_det = [i for i, k in enumerate(self.masked) if k]
        layers = [(self.masks[i].mask, self.p_moving[i]) for i in self.layer_det]
        if self.blobs is not None:
            layers.append((self.blobs, self.motion.cfg.blob_prior))
            self.layer_det.append(-1)
        for m, p in self.bridged:
            layers.append((m, p))
            self.layer_det.append(-2)
        return layers

    def _bridge(self):
        """B9: update the per-track memory with this frame's masked detections and bridge the
        masked tracks that were missed."""
        self.bridged = []
        if self.bridge_frames <= 0:
            return
        p_now = [d.prior if self.motion is None else self.motion.p_moving(d.track_id, d.prior) for d in self.dets]
        present = set()
        for d, m, p in zip(self.dets, self.masks, p_now):
            if d.track_id < 0 or p < self.min_prior:
                continue
            present.add(d.track_id)
            c = np.array([(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2], float)
            old = self._seen.get(d.track_id)
            vel = (c - old["c"]) if old is not None and old["age"] == 0 else np.zeros(2)
            self._seen[d.track_id] = {"mask": m.mask, "c": c, "vel": vel, "p": p, "age": 0}
        for tid in list(self._seen):
            if tid in present:
                continue
            s = self._seen[tid]
            s["age"] += 1
            if s["age"] > self.bridge_frames:
                del self._seen[tid]
                continue
            dx, dy = s["vel"] * s["age"]
            h, w = s["mask"].shape
            shifted = cv2.warpAffine(s["mask"].astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                     flags=cv2.INTER_NEAREST, borderValue=0) > 0
            self.bridged.append((shifted, s["p"]))

    def _union(self, layers) -> np.ndarray:
        u = np.zeros(self._edges.mask.shape, bool)
        for m, _ in layers:
            u |= m
        return u

    def detect_spec(self) -> dict:
        """What the frame-only stage needs besides the detector (picklable: a front-end process
        runs detect_stage with it, see dtvo/frontend_mp.py)."""
        return {"min_prior": self.min_prior, "ecfg": self.ecfg, "mcfg": self.mcfg,
                "refine_all": self.motion is not None}

    def detect(self, frame: PreparedFrame, edges: EdgeMap) -> dict:
        """The frame-only part of a call: detect, cut out with depth, split the edges. Uses no
        tracking state, so the frame prefetcher can run it ahead (frames in order: the detector
        keeps track ids). Pass the result to __call__ as `pre`."""
        return detect_stage(self.detector, frame, edges, **self.detect_spec())

    def __call__(self, frame: PreparedFrame, edges: EdgeMap, pre: dict | None = None) -> list[tuple[np.ndarray, float]]:
        """pre: detect(frame, edges) if already run (frame prefetcher)."""
        if pre is None:
            pre = self.detect(frame, edges)
        dets, masks, split = pre["dets"], pre["masks"], pre["split"]
        self.dets, self.masks, self.split, self._edges = dets, masks, split, edges
        self.retracked = False
        self._base_logodds = None
        self.motion_res = MotionResult()
        # first pass: last frame's blobs (the mover has shifted a little since: they are grown)
        self.blobs = None if self.motion is None else self.motion.blobs
        self._bridge()
        self.ms = dict(pre["ms"])
        return self._layers()

    def motion_update(self, frame: PreparedFrame, T_wc: np.ndarray, pose_ok: bool):
        if self.motion is None:
            return None
        t0 = time.perf_counter()
        before = self._union(self._layers())
        first = (self.p_moving, self.masked, self.layer_det, self.blobs)
        # repeated rounds within one frame (B7) judge again from the evidence before this frame,
        # so the frame's depth evidence is counted once
        if self._base_logodds is None:
            self._base_logodds = dict(self.motion.logodds)
        else:
            self.motion.logodds = dict(self._base_logodds)
        lvl = frame.levels[self.motion.cfg.level]
        self.motion_res = self.motion.update(lvl, T_wc, pose_ok, self.dets, [m.mask for m in self.masks],
                                             self._edges.mask.shape)
        if not self.motion_res.checked:
            self.motion.blobs = first[3]     # no new evidence: keep last blobs for the next frame
        else:
            self.blobs = self.motion.blobs
        layers = self._layers()
        moved = int((self._edges.mask & (before ^ self._union(layers))).sum())
        self.ms["motion"] = 1000 * (time.perf_counter() - t0)
        if moved < self.retrack_min_edges:
            # DTVO keeps the first pass: this frame's state stays what it tracked with
            # (the updated P(moving) and blobs take effect from the next frame)
            self.p_moving, self.masked, self.layer_det, self.blobs = first
            return None
        self.retracked = True
        return layers

    def commit(self, frame: PreparedFrame, T_wc: np.ndarray, ok: bool):
        if self.motion is not None:
            self.motion.commit(frame.levels[self.motion.cfg.level], T_wc, ok)


def detect_stage(detector, frame: PreparedFrame, edges: EdgeMap, min_prior: float, ecfg: EdgeConfig,
                 mcfg: MaskConfig, refine_all: bool) -> dict:
    """MovingObjectMask.detect: detect, cut out with depth (box 3), split the edges (box 4)."""
    t1 = time.perf_counter()
    dets = detector(frame.rgb)
    t2 = time.perf_counter()
    disc = depth_discontinuities(frame.full.depth, frame.full.valid, ecfg, 0) if dets else None
    # suspects get the (slower) depth refinement, as in run_detection; with a motion check
    # (refine_all) every detection may turn out to move, so all of them are refined
    refine = [refine_all or is_suspect(d.prior) or d.prior >= min_prior for d in dets]
    # one cut-out per detection, in parallel (OpenCV / C++ release the GIL); results in order
    from ..common.pool import pool
    jobs = [pool().submit(cut_out, d, frame.full, disc, mcfg, refine=r) for d, r in zip(dets, refine)]
    masks = [j.result() for j in jobs]
    t3 = time.perf_counter()
    split = split_edges(edges, dets, masks)
    t4 = time.perf_counter()
    return {"dets": dets, "masks": masks, "split": split,
            "ms": {"detect": 1000 * (t2 - t1), "mask": 1000 * (t3 - t2), "associate": 1000 * (t4 - t3)}}
