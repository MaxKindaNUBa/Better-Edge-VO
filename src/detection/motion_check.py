"""Step 8 - DOES THE OBJECT ACTUALLY MOVE? (depth-change motion check)

The class prior says what *may* move (a person, a chair); depth says what *did*. A big
object close to the camera that moves changes the depth by tens of cm over a large area,
while a small camera-pose error only shows up as thin lines along depth jumps, so big
movers are easy to tell apart.

    reference = a recent frame (ref_gap frames back) with a trusted pose
    a. warp the reference depth into the current view with the two estimated camera poses
       (z-buffer: nearest surface wins)                           -> predicted depth
    b. changed   = |current - predicted| > max(floor, k * Kinect sigma(z))
       appeared  = current is that much CLOSER than predicted (something is now in front)
       (a constant depth offset over the background, i.e. a camera error along the
        viewing direction, is removed first: the median background difference)
    c. opening (erase thin lines: pose error at depth jumps)
    d. pose check: too much of the background changed -> the pose is wrong, skip this frame
    e. per detection: share of its depth pixels that changed
          >= moving_frac -> evidence "moving",  <= static_frac -> evidence "static"
       P(moving) per tracked object as log-odds: starts at the class prior, + llr_moving /
       + llr_static per frame (fast to mask, slow to unmask), clipped
    f. "appeared" blobs that no detection claims (balloon, box, door the detector misses)
       are masked as their own layer

Masked = P(moving) >= min_prior (same threshold as the prior-only filter), so with no depth
evidence the behaviour is exactly the prior-only one.

Cue combination as in LaValle, Virtual Reality, ch. 6.4 (class prior x depth cue x history).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ..common.preprocess import FrameLevel, kinect_depth_sigma


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class MotionConfig:
    level: int = 1                  # pyramid level for the comparison (1 = half resolution)
    ref_gap: int = 5                # reference frame this many frames back (~0.17 s at 30 Hz)
    k_sigma: float = 6.0            # b. change threshold in Kinect noise sigmas...
    floor_m: float = 0.06           #    ...but at least this (camera pose error)
    open_px: int = 2                # c. opening radius (check-level pixels; 2 = ~4 px full res)
    max_scene_frac: float = 0.20    # d. background share allowed to change before the pose is distrusted
    min_valid_px: int = 150         # e. object needs this many depth pixels (check level) to judge
    moving_frac: float = 0.12       # e. changed share -> moving evidence
    static_frac: float = 0.04       # e. changed share -> static evidence
    llr_moving: float = 2.5         # e. log-odds added per frame
    llr_static: float = -1.0
    logodds_clip: tuple = (-3.0, 6.0)   # lower bound: a still person starts moving -> masked within ~1 frame
    blobs: bool = True              # f. mask unclaimed appeared blobs at all
    blob_from: str = "appeared"     # f. B7 variant "changed": blobs from any depth change, not only "now in front"
    min_blob_px: int = 200          # f. appeared blob (check level, ~0.25 % of the image)
    blob_claim: float = 0.5         # f. blob mostly inside a detection -> that detection's business
    blob_margin_px: int = 4         # f. growth of a blob mask (full-resolution px)
    blob_prior: float = 0.6         # f. edge-budget priority of a blob (below people: may be given back)


@dataclass
class _Ref:
    depth: np.ndarray               # check-level depth (m), 0 = invalid
    T_wc: np.ndarray
    ok: bool


@dataclass
class MotionResult:
    """What the check saw on one frame (for logging)."""
    checked: bool = False           # a reference was available and the pose trusted
    skipped: str = ""               # why not: "no_ref" / "pose_lost" / "scene_changed"
    scene_frac: float = 0.0         # background share that changed
    offset_m: float = 0.0           # median background depth difference removed
    frac: list | None = None        # per detection: changed share (nan = not judged)
    blob_px: int = 0                # unclaimed appeared pixels (check level)


class MotionCheck:
    def __init__(self, cfg: MotionConfig = MotionConfig()):
        self.cfg = cfg
        self.refs: deque[_Ref] = deque(maxlen=cfg.ref_gap + 1)
        self.logodds: dict[int, float] = {}     # track id -> log-odds of moving
        self.blobs = None                       # full-res bool mask of the last unclaimed blobs
        self.last = MotionResult()

    # ---------------------------------------------------------------- state
    def p_moving(self, track_id: int, prior: float) -> float:
        if track_id < 0:
            return prior
        return sigmoid(self.logodds.setdefault(track_id, logit(prior)))

    def commit(self, level: FrameLevel, T_wc: np.ndarray, ok: bool):
        """Store this frame (with its final pose) as a future reference."""
        self.refs.append(_Ref(np.where(level.valid, level.depth, 0.0).astype(np.float32), T_wc.copy(), ok))

    def _reference(self) -> _Ref | None:
        for r in self.refs:          # oldest first = closest to ref_gap frames back
            if r.ok:
                return r
        return None

    # ---------------------------------------------------------------- the check
    def predicted_depth(self, ref: _Ref, T_wc: np.ndarray, level: FrameLevel) -> np.ndarray:
        """a. reference depth warped into the current view (0 = no prediction)."""
        cam = level.camera
        h, w = ref.depth.shape
        v, u = np.nonzero(ref.depth > 0)
        z = ref.depth[v, u].astype(np.float64)
        P = np.column_stack([(u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z])
        T = np.linalg.inv(T_wc) @ ref.T_wc                      # reference -> current
        Pc = P @ T[:3, :3].T + T[:3, 3]
        from ..dtvo import tracking   # lazy: C++ core if built (same result, no np.minimum.at)
        if tracking.use_cpp():
            return tracking._core.forward_zbuffer(Pc, float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy), h, w)
        zc = Pc[:, 2]
        ok = zc > 0.1
        uu = np.round(cam.fx * Pc[ok, 0] / zc[ok] + cam.cx).astype(np.int64)
        vv = np.round(cam.fy * Pc[ok, 1] / zc[ok] + cam.cy).astype(np.int64)
        inb = (uu >= 0) & (vv >= 0) & (uu < w) & (vv < h)
        zbuf = np.full(h * w, np.inf, np.float32)
        np.minimum.at(zbuf, vv[inb] * w + uu[inb], zc[ok][inb].astype(np.float32))
        zbuf = zbuf.reshape(h, w)
        # forward warping leaves 1-px cracks: fill them from the 3x3 neighbourhood (nearest wins)
        zbuf = np.where(np.isfinite(zbuf), zbuf, cv2.erode(zbuf, np.ones((3, 3), np.uint8)))
        return np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32)

    def update(self, level: FrameLevel, T_wc: np.ndarray, pose_ok: bool,
               dets: list, obj_masks: list[np.ndarray], full_shape: tuple[int, int]) -> MotionResult:
        """Run the check for the current frame (pose from the first tracking pass) and update
        every detection's P(moving). Returns what it saw; self.blobs holds the unclaimed blobs."""
        c = self.cfg
        res = MotionResult(frac=[float("nan")] * len(dets))
        self.last = res
        self.blobs = None
        ref = self._reference()
        if ref is None:
            res.skipped = "no_ref"
            return res
        if not pose_ok:
            res.skipped = "pose_lost"
            return res
        h, w = level.depth.shape
        zp = self.predicted_depth(ref, T_wc, level)
        zc = np.where(level.valid, level.depth, 0.0)
        both = (zp > 0) & (zc > 0)
        objs = [m if m.shape == (h, w) else cv2.resize(m.astype(np.uint8), (w, h),
                                                        interpolation=cv2.INTER_NEAREST) > 0
                for m in obj_masks]
        any_obj = np.zeros((h, w), bool)
        for m in objs:
            any_obj |= m
        bg = both & ~any_obj
        diff = zc - zp
        if bg.sum() > 100:
            res.offset_m = float(np.median(diff[bg]))
            diff = diff - res.offset_m
        thr = np.maximum(c.floor_m, c.k_sigma * kinect_depth_sigma(zc))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c.open_px + 1, 2 * c.open_px + 1))
        changed = cv2.morphologyEx((both & (np.abs(diff) > thr)).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
        appeared = cv2.morphologyEx((both & (diff < -thr)).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
        res.scene_frac = float(changed[bg].mean()) if bg.any() else 0.0
        if res.scene_frac > c.max_scene_frac:
            res.skipped = "scene_changed"
            return res
        res.checked = True
        lo, hi = c.logodds_clip
        for j, (d, m) in enumerate(zip(dets, objs)):
            n = int((m & both).sum())
            if n < c.min_valid_px:
                continue
            f = float((changed & m).sum() / n)
            res.frac[j] = f
            if d.track_id < 0:
                continue
            L = self.logodds.setdefault(d.track_id, logit(d.prior))
            if f >= c.moving_frac:
                L += c.llr_moving
            elif f <= c.static_frac:
                L += c.llr_static
            self.logodds[d.track_id] = float(np.clip(L, lo, hi))
        # f. appeared blobs nobody claims
        src = changed if c.blob_from == "changed" else appeared
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(src.astype(np.uint8), connectivity=8)
        blobs = np.zeros((h, w), bool)
        for b in range(1, n_lab if c.blobs else 1):
            if stats[b, cv2.CC_STAT_AREA] < c.min_blob_px:
                continue
            region = lab == b
            if (region & any_obj).sum() > c.blob_claim * region.sum():
                continue
            blobs |= region
        res.blob_px = int(blobs.sum())
        if res.blob_px:
            H, W = full_shape
            full = cv2.resize(blobs.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            r = c.blob_margin_px
            self.blobs = cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        return res
