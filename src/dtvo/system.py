"""DTVO system (Yan, Li, Zhou 2022): tracking + local mapping, RGB-D mode (Sec. 4.5).

Per frame:
  box 1  prepare_frame            undistort, depth in metres, 3-level pyramid
  box 2  detect_edges_pyramid     adaptive Canny, every edge kept
         edge_filter (optional)   drop the edges of moving objects (run_dynamic.py); without
                                  it this is plain DTVO
         build_dt_pyramid         distance-transform map of the current frame
  track  4 motion hypotheses -> weighted coarse-to-fine DT alignment to the reference keyframe
  KF?    Sec. 5.1: > 20 frames, or translation / rotation threshold, or an edge type lost
         too many of its matches -> the frame becomes a keyframe, but only if it has enough
         edges with depth, spread over the image, to hold its position (not in the paper;
         otherwise the old keyframe is kept)
  map    depth propagation + sliding-window optimisation + marginalisation

The paper runs tracking and mapping in two threads; here they run one after the other
(the window optimisation finishes before the next frame is tracked), which makes runs
deterministic and gives the result the threaded version converges to.
"""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from ..common.dataset import Camera, RawFrame
from ..common.edges import EDGE_DEPTH, EdgeConfig, EdgeMap, detect_edges_pyramid, remove_edges_pyramid
from ..common.preprocess import PrepConfig, PreparedFrame, prepare_frame
from .local_mapping import Keyframe, LocalMapper, MappingConfig
from .tracking import (N_TYPES, TrackConfig, TrackResult, block_dt_pyramid, build_dt_pyramid, cache_edge_orientation,
                       depth_consistency, evaluate_pose, image_gradient, track, vertex_normal_maps)
from .se3 import inv, orthonormalize, rot_angle_deg, scale_motion


@dataclass
class KeyframeConfig:
    max_frames: int = 20            # "more than 20 frames have passed"
    max_translation: float = 0.10   # m
    max_rotation_deg: float = 8.0
    type_keep_ratio: float = 0.55   # new KF if a main edge type keeps < this share of its matches
    type_min_count: int = 150       # ...only for types with enough reference pixels to judge
    max_lost_frames: int = 5        # after this many lost frames in a row, re-anchor a keyframe
    suspect_ratio: float = 0.6      # a frame matching fewer edges than this...
    suspect_jump_m: float = 0.10    # ...whose pose jumps this far from the motion model...
    suspect_jump_deg: float = 15.0  # ...(or turns this much) is treated as lost
    # Keyframe support (not in the paper): a keyframe with few edges is barely held in place by
    # the window optimisation and can slide by metres. Unmasked frames never go below ~1,600 /
    # ~150 depth edges (TUM structure_notexture, walking_xyz); some leave a quadrant empty.
    min_ref_points: int = 1000      # level-0 edges with depth
    min_top_points: int = 80        # coarsest-level edges with depth
    min_cells: int = 2              # image quadrants holding >= cell_share of those edges
    cell_share: float = 0.05
    unmask_below_prior: float = 0.7  # edge budget: masked objects below this prior may be given back
    # Speed limit (not in the paper): what the camera's carrier can physically do, known before
    # any data is seen - a handheld / head-worn camera moves at most ~1.5 m/s (fast walk) and
    # turns at most ~240 deg/s. Scaled by the time since the last trusted frame (timestamps).
    # A tracked pose beyond it is wrong whatever its match ratio: a degenerate alignment can
    # "match" 100 % of edges by pushing the scene far away so all points collapse onto one edge.
    # The motion model is limited to it too, and fades while coasting.
    max_speed_mps: float = 1.5
    max_turn_dps: float = 240.0
    coast_damping: float = 0.8      # velocity kept per coasted frame (unknown motion -> slow down)


@dataclass
class DTVOConfig:
    prep: PrepConfig = field(default_factory=PrepConfig)
    # Lower Canny floor than the edge demo: in low-texture scenes (fr3 structure_notexture)
    # the faint wall folds are the only edges besides the floor line, and with that line
    # alone the pose is unobservable (248 m ATE at 60, 1.5 cm at 25; textured scenes unchanged).
    edges: EdgeConfig = field(default_factory=lambda: EdgeConfig(min_high=25.0))
    track: TrackConfig = field(default_factory=TrackConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    keyframe: KeyframeConfig = field(default_factory=KeyframeConfig)
    seed: int = 0


# Best masked-DTVO tracking found by the benchmark (results/bench/summary.md, config
# E15_icp0.3_grid4000): orientation-aware DT (A1a, 8 bins) + joint edge + depth ICP term (A3,
# weight 0.3) + grid edge selection (4000 keyframe edges). The DTVOConfig defaults stay the
# paper's DTVO, which is the plain baseline.
BEST_MASKED_TRACK = {"oriented_bins": 8, "icp_weight": 0.3, "ref_select": "grid", "ref_points": 4000}


def best_masked_config(cfg: DTVOConfig | None = None) -> DTVOConfig:
    """A copy of cfg (default: DTVOConfig()) with BEST_MASKED_TRACK applied."""
    import copy
    out = copy.deepcopy(cfg) if cfg is not None else DTVOConfig()
    for k, v in BEST_MASKED_TRACK.items():
        setattr(out.track, k, v)
    return out


@dataclass
class FrameInput:
    """The frame-only part of processing a frame (DTVO.prepare_input): needs no tracking state,
    so it can be computed ahead of time in another thread (pipeline.prefetched)."""
    frame: PreparedFrame
    edges: list[EdgeMap]          # all detected edges, every pyramid level
    pre: dict | None              # the edge filter's frame-only stage (MovingObjectMask.detect)
    t_prepare: float              # seconds spent on each part, for DTVO.times
    t_edges: float
    t_detect: float
    raw: RawFrame | None = None   # the frame it was prepared from


def prepare_frame_input(raw: RawFrame, camera: Camera, cfg: "DTVOConfig") -> FrameInput:
    """DTVO.prepare_frame_input: undistort + pyramid, edges on every level, and the per-frame
    maps the tracker will read (cached per frame, see common/memo.py)."""
    t0 = time.perf_counter()
    frame = prepare_frame(raw, camera, cfg.prep)
    t1 = time.perf_counter()
    edges = detect_edges_pyramid(frame, cfg.edges)
    need_vn, need_g = frame_maps_needed(cfg.track)
    for lvl, em in zip(frame.levels, edges):
        if need_vn:
            vertex_normal_maps(lvl)
        if need_g:
            image_gradient(lvl.gray)
            cache_edge_orientation(lvl.gray, em)
    t2 = time.perf_counter()
    return FrameInput(frame, edges, None, t1 - t0, t2 - t1, 0.0, raw)


def frame_maps_needed(t: TrackConfig) -> tuple[bool, bool]:
    """(vertex / normal maps, image gradients): which per-frame maps tracking with t reads."""
    return t.icp_weight > 0, t.oriented_bins > 0 or t.appearance


@dataclass
class FrameRecord:
    timestamp: float
    kf_id: int
    T_kc: np.ndarray          # current camera -> keyframe
    inlier_ratio: float
    hypothesis: str
    lost: bool
    is_keyframe: bool
    n_edges: int              # edges the tracker used (after the edge filter)
    n_masked: int = 0         # edges removed by the edge filter
    n_ref_points: int = 0     # level-0 edges with depth (keyframe support)
    n_unmasked: int = 0       # masked objects given back by the edge budget
    kf_refused: bool = False  # a keyframe was due, but the frame had too few edges to anchor it
    weak_kf: bool = False     # keyframe re-anchored after a lost run (pose from the motion model)
    ba_rejected: bool = False  # this keyframe's window optimisation moved a keyframe too far: undone
    too_fast: bool = False    # tracked pose broke the speed limit (treated as lost)
    selected: str = ""        # S: "" (no selection), "masked" or "plain" (whose pose was kept)
    sel_cost_masked: float = float("nan")   # S: judge cost of each candidate (nan = not judged)
    sel_cost_plain: float = float("nan")


@dataclass
class FrameDebug:
    """What the last processed frame looked like to the tracker (for visualisation)."""
    rgb: np.ndarray               # undistorted colour image
    edge_mask: np.ndarray         # all detected edges, full resolution
    ref_P: np.ndarray | None      # reference keyframe edge points (keyframe frame), None on frame 0
    T_cr: np.ndarray | None       # tracked reference -> current transform
    camera: Camera
    inlier_ratio: float
    lost: bool
    is_keyframe: bool
    dropped: np.ndarray | None = None   # edges removed by the edge filter, full resolution
    kept_layers: list[int] = field(default_factory=list)   # filter masks applied (not given back)


# (prepared frame, full-resolution edges) -> [(H x W bool mask, prior)] of objects whose edges
# are left out; the prior orders which ones the edge budget may give back first
EdgeFilter = Callable[[PreparedFrame, EdgeMap], "list[tuple[np.ndarray, float]]"]


class DTVO:
    def __init__(self, camera: Camera, cfg: DTVOConfig = DTVOConfig()):
        self.camera, self.cfg = camera, cfg
        self.mapper = LocalMapper(cfg.mapping)
        self.keyframes: dict[int, Keyframe] = {}
        self.kf: Keyframe | None = None
        self.records: list[FrameRecord] = []
        self.T_prev = None
        self.rng = np.random.default_rng(cfg.seed)
        self.times = {"prepare": 0.0, "edges+DT": 0.0, "tracking": 0.0, "mapping": 0.0}
        self.frame_index = 0
        self.lost_run = 0
        self.debug: FrameDebug | None = None
        self.T_good, self.motion_good = np.eye(4), np.eye(4)   # last frame not flagged lost
        self.t_prev = self.t_good = 0.0                         # their timestamps
        self.velocity = np.eye(4)   # motion per frame (speed-limited), for hypotheses and coasting
        self.retracked = False      # last frame was tracked twice (edge filter's motion check changed the mask)
        self._soft_p = None         # B6b: P(moving) of softly kept objects in the current frame
        self._frame = None          # last prepared frame
        # What tracking reads of the current keyframe (pose, reference levels, per-type counts):
        # a snapshot, so a background mapping job can rewrite the keyframe meanwhile
        self._ref_T_wk = None
        self._ref_levels = None
        self._ref_counts = None
        self._map_pool: ThreadPoolExecutor | None = None
        self._map_job: Future | None = None
        self._map_record: int | None = None   # index of the record of the keyframe being mapped

    # ------------------------------------------------------------------------- keyframe snapshot
    def _snapshot_kf(self):
        self._ref_T_wk = self.kf.T_wk.copy()
        self._ref_levels = list(self.kf.ref_levels)
        self._ref_counts = self.kf.type_counts.copy()

    def _background_mapping(self) -> bool:
        return self.cfg.mapping.background and not self.cfg.track.static_weights

    def _map_job_run(self, kf: Keyframe) -> float:
        t0 = time.perf_counter()
        self.mapper.add_keyframe(kf)
        return time.perf_counter() - t0

    def _join_mapping(self):
        """Wait for the background mapping job (if any); tracking then uses the optimised keyframe."""
        if self._map_job is None:
            return
        self.times["mapping"] += self._map_job.result()
        self._map_job = None
        self._snapshot_kf()
        if self._map_record is not None and self._map_record < len(self.records):
            self.records[self._map_record].ba_rejected = self.mapper.last_rejected
        self._map_record = None

    def finish(self):
        """Complete pending background work (called by trajectory())."""
        self._join_mapping()

    # -------------------------------------------------------------------------
    def _new_keyframe(self, T_wc, frame, edge_maps, dts, full_edge_maps=None) -> Keyframe:
        self._join_mapping()   # the previous keyframe's job first (it uses self.rng, the window)
        kf = Keyframe(len(self.keyframes), self.frame_index, T_wc, frame, edge_maps, dts,
                      self.cfg.mapping, self.cfg.track, self.rng,
                      soft_p=self._soft_p if self.cfg.track.static_weights else None,
                      full_edge_maps=full_edge_maps)
        self.keyframes[kf.id] = kf
        self.kf = kf
        if self._background_mapping():
            self._snapshot_kf()          # tracking reads this until the job is joined
            if self._map_pool is None:
                self._map_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mapping")
            self._map_job = self._map_pool.submit(self._map_job_run, kf)
            self._map_record = len(self.records)   # this keyframe's frame record comes next
        else:
            self.times["mapping"] += self._map_job_run(kf)
            self._snapshot_kf()
        return kf

    def _need_keyframe(self, res, frames_since: int) -> bool:
        c = self.cfg.keyframe
        if frames_since > c.max_frames:
            return True
        T = res.T_cr
        if np.linalg.norm(T[:3, 3]) > c.max_translation or rot_angle_deg(T[:3, :3]) > c.max_rotation_deg:
            return True
        ref = self._ref_counts[:N_TYPES - 1]
        big = ref >= c.type_min_count
        return bool(np.any(res.type_inliers[:N_TYPES - 1][big] < c.type_keep_ratio * ref[big]))

    def _limit(self, T: np.ndarray, dt: float) -> np.ndarray:
        """Motion T over dt seconds, scaled down (on the manifold) to the speed limit."""
        c = self.cfg.keyframe
        s = min(1.0, c.max_speed_mps * dt / max(np.linalg.norm(T[:3, 3]), 1e-12),
                c.max_turn_dps * dt / max(rot_angle_deg(T[:3, :3]), 1e-12))
        return T if s >= 1.0 else scale_motion(T, s)

    def _support(self, edge_maps: list[EdgeMap]) -> tuple[int, int, int]:
        """(level-0 edges with depth, coarsest-level edges with depth, image quadrants holding
        at least cell_share of the level-0 ones): what a keyframe built from these edges has."""
        e0 = edge_maps[0]
        uv = e0.uv[e0.label == EDGE_DEPTH]
        h, w = e0.mask.shape
        per = np.bincount((uv[:, 0] >= w // 2) + 2 * (uv[:, 1] >= h // 2), minlength=4)
        cells = int((per >= max(1, self.cfg.keyframe.cell_share * len(uv))).sum())
        return len(uv), int((edge_maps[-1].label == EDGE_DEPTH).sum()), cells

    def _can_anchor(self, s: tuple[int, int, int]) -> bool:
        c = self.cfg.keyframe
        return s[0] >= c.min_ref_points and s[1] >= c.min_top_points and s[2] >= c.min_cells

    def _filter_edges(self, edge_maps, layers):
        """Remove the edge filter's layers, then the edge budget: while the frame has too few
        edges to anchor a keyframe, give back the least likely movers (lowest prior first;
        objects at or above unmask_below_prior, e.g. people, are never given back)."""
        layers = layers or []
        # B6b: layers below soft_below are kept (their edges stay), remembered as P(moving) per
        # pixel so a new keyframe starts their points with a low static weight
        t = self.cfg.track
        self._soft_p = None
        if t.static_weights and t.soft_below > 0:
            soft = [l for l in layers if l[1] < t.soft_below]
            # kept in place as empty masks, so layer indices (FrameDebug.kept_layers) still match
            layers = [(np.zeros_like(m), p) if p < t.soft_below else (m, p) for m, p in layers]
            if soft:
                self._soft_p = np.zeros(edge_maps[0].mask.shape, np.float32)
                for m, p in soft:
                    self._soft_p[m] = np.maximum(self._soft_p[m], p)
        kept = list(range(len(layers)))

        def apply(kept):
            if not kept:
                return edge_maps, None
            drop = np.zeros(edge_maps[0].mask.shape, bool)
            for i in kept:
                drop |= layers[i][0]
            return remove_edges_pyramid(edge_maps, drop), drop

        filtered, drop = apply(kept)
        support = self._support(filtered)
        for i in sorted(kept, key=lambda i: layers[i][1]):
            if self._can_anchor(support) or layers[i][1] >= self.cfg.keyframe.unmask_below_prior:
                break
            kept.remove(i)
            filtered, drop = apply(kept)
            support = self._support(filtered)
        dropped = None if drop is None else edge_maps[0].mask & drop
        return filtered, dropped, drop, kept, len(layers) - len(kept), support

    def _select(self, res_m: TrackResult, frame: PreparedFrame, all_edges, dts, hyps):
        """S: track the frame again with every edge (plain DTVO against the keyframe's unmasked
        points) and keep whichever pose the depth check prefers. Returns (result, record info)."""
        t = self.cfg.track
        self._sel_force_kf = False
        weak = res_m.lost or res_m.inlier_ratio < t.select_weak_ratio
        if t.select == "weak" and not weak:
            return res_m, ("", float("nan"), float("nan"))
        t0 = time.perf_counter()
        tp = replace(t, icp_weight=0.0, static_weights=False)
        dts_p = build_dt_pyramid(all_edges, frame.levels, t.oriented_bins, t.appearance, False)
        res_p = track(self.kf.full_ref, dts_p, hyps, tp)
        L = t.select_level
        costs, _ = depth_consistency(self.kf.sel_level, self.kf.sel_blocked, frame.levels[L], dts[L].blocked,
                                     [res_m.T_cr, res_p.T_cr], t)
        cm, cp = costs if costs is not None else (float("nan"), float("nan"))
        if res_p.lost and not res_m.lost:
            plain = False
        elif res_m.lost and not res_p.lost:
            plain = True
        else:
            plain = costs is not None and cp < (1.0 - t.select_margin) * cm
        self.times["selection"] = self.times.get("selection", 0.0) + time.perf_counter() - t0
        if not plain:
            return res_m, ("masked", cm, cp)
        # plain pose; its match ratio / lost flag, but the per-type matches of the (masked)
        # keyframe points at that pose, which the keyframe test compares with their counts
        ev = evaluate_pose(self._ref_levels[0], dts[0], res_p.T_cr, res_p.hypothesis, t)
        self._sel_force_kf = t.select_kf and weak and not res_p.lost
        return TrackResult(res_p.T_cr, res_p.inlier_ratio, ev.type_inliers, res_p.energy,
                           "plain:" + res_p.hypothesis, res_p.lost), ("plain", cm, cp)

    def prepare_input(self, raw: RawFrame, edge_filter: EdgeFilter | None = None) -> FrameInput:
        """Frame-only work: undistort + pyramid, edges on every level, the edge filter's
        detection stage (if it has one), and the per-frame maps the tracker will read (depth
        normals for A3, image gradients for A1a / A2; cached per frame, see common/memo.py)."""
        return self.detect_input(self.prepare_frame_input(raw), edge_filter)

    def prepare_frame_input(self, raw: RawFrame) -> FrameInput:
        """prepare_input without the edge filter's detection stage (pre = None)."""
        return prepare_frame_input(raw, self.camera, self.cfg)

    def detect_input(self, inp: FrameInput, edge_filter: EdgeFilter | None = None) -> FrameInput:
        """Add the edge filter's detection stage (MovingObjectMask.detect) to a prepared input."""
        detect = getattr(edge_filter, "detect", None)
        if detect is not None:
            t0 = time.perf_counter()
            inp.pre = detect(inp.frame, inp.edges[0])
            inp.t_detect = time.perf_counter() - t0
        return inp

    def process(self, raw: RawFrame | FrameInput, edge_filter: EdgeFilter | None = None) -> np.ndarray:
        """Track one frame; returns its current world pose estimate T_wc (see _process).
        An edge filter with a commit() method is told the frame's final pose."""
        T_wc = self._process(raw, edge_filter)
        commit = getattr(edge_filter, "commit", None)
        if commit is not None:
            commit(self._frame, T_wc, not self.records[-1].lost)
        return T_wc

    def _process(self, raw: RawFrame | FrameInput, edge_filter: EdgeFilter | None = None) -> np.ndarray:
        """Track one frame; returns its current world pose estimate T_wc.

        edge_filter: edges under the masks it returns are removed on every pyramid level
        before the DT map is built, so they are neither tracked against nor become
        keyframe reference points (subject to the edge budget, see _filter_edges)."""
        inp = raw if isinstance(raw, FrameInput) else self.prepare_input(raw, edge_filter)
        frame = inp.frame
        self._frame = frame
        t1 = time.perf_counter()
        edge_maps = inp.edges
        all_edges = edge_maps
        dropped, drop_region, kept, n_unmasked, t_filter = None, None, [], 0, 0.0

        def masked_inputs(layers):
            maps, drp, region, kpt, n_un, sup = self._filter_edges(all_edges, layers)
            d = build_dt_pyramid(maps, frame.levels, self.cfg.track.oriented_bins, self.cfg.track.appearance,
                                 self.cfg.track.icp_weight > 0)
            if region is not None and self.cfg.track.occlusion_mask:
                # keyframe points hidden behind the removed objects are left out (tracking.py)
                block_dt_pyramid(d, region, self.cfg.track.mask_margin_px)
            return maps, drp, region, kpt, n_un, sup, d

        if edge_filter is not None:
            tf = time.perf_counter()
            layers = (edge_filter(frame, all_edges[0]) if inp.pre is None
                      else edge_filter(frame, all_edges[0], pre=inp.pre))
            t_filter = time.perf_counter() - tf
            self.times["edge filter"] = self.times.get("edge filter", 0.0) + t_filter + inp.t_detect
            edge_maps, dropped, drop_region, kept, n_unmasked, support, dts = masked_inputs(layers)
        else:
            support = self._support(edge_maps)
            dts = build_dt_pyramid(edge_maps, frame.levels, self.cfg.track.oriented_bins, self.cfg.track.appearance,
                                   self.cfg.track.icp_weight > 0)
        n_masked = 0 if dropped is None else int(dropped.sum())
        can_anchor = self._can_anchor(support)
        t2 = time.perf_counter()
        self.times["prepare"] += inp.t_prepare
        self.times["edges+DT"] += inp.t_edges + (t2 - t1 - t_filter)
        n_edges = len(edge_maps[0].uv)

        def record(kf_id, T_kc, ratio, hyp, lost, is_kf, refused=False, weak=False, ba_rejected=False,
                   too_fast=False):
            self.records.append(FrameRecord(frame.timestamp, kf_id, T_kc, ratio, hyp, lost, is_kf, n_edges,
                                            n_masked, support[0], n_unmasked, refused, weak, ba_rejected,
                                            too_fast, *sel_info))

        sel_info = ("", float("nan"), float("nan"))
        self._sel_force_kf = False
        full = all_edges if edge_filter is not None and self.cfg.track.select != "off" else None

        if self.kf is None:  # RGB-D: no initialisation needed, first frame = first keyframe
            kf = self._new_keyframe(np.eye(4), frame, edge_maps, dts, full)
            record(kf.id, np.eye(4), 1.0, "init", False, True, weak=not can_anchor)
            self.debug = FrameDebug(frame.rgb, edge_maps[0].mask, None, None, frame.levels[0].camera,
                                    1.0, False, True, dropped, kept)
            self.T_prev = np.eye(4)
            self.t_prev = self.t_good = frame.timestamp
            self.frame_index += 1
            return self.T_prev

        # Sec. 4.2: constant / no / half / double motion hypotheses
        prev, motion = self.T_prev, self.velocity
        if self._map_job is not None and self.frame_index - self.kf.frame_index >= self.cfg.mapping.background_lag:
            self._join_mapping()
        T_kw = self._ref_T_wk
        hyps = {name: inv(prev @ scale_motion(motion, s)) @ T_kw
                for name, s in (("constant", 1.0), ("none", 0.0), ("half", 0.5), ("double", 2.0))}
        t3 = time.perf_counter()
        res = track(self._ref_levels, dts, hyps, self.cfg.track)
        self.times["tracking"] += time.perf_counter() - t3
        T_wc = orthonormalize(T_kw @ inv(res.T_cr))
        self.retracked = False
        motion_update = getattr(edge_filter, "motion_update", None)
        if motion_update is not None:
            # Step 8 (motion check): the filter judges with this pose what actually moves; if
            # its verdict changes the mask, track again with the new mask.
            c = self.cfg.keyframe
            for _ in range(max(1, self.cfg.track.motion_iters)):   # B7: > 1 round
                moved = inv(self.T_good) @ T_wc
                dt_good = frame.timestamp - self.t_good
                pose_ok = (not res.lost and res.inlier_ratio >= c.suspect_ratio
                           and np.linalg.norm(moved[:3, 3]) <= c.max_speed_mps * dt_good
                           and rot_angle_deg(moved[:3, :3]) <= c.max_turn_dps * dt_good)
                tf = time.perf_counter()
                new_layers = motion_update(frame, T_wc, pose_ok)
                self.times["edge filter"] += time.perf_counter() - tf
                if new_layers is None:
                    break
                self.retracked = True
                edge_maps, dropped, drop_region, kept, n_unmasked, support, dts = masked_inputs(new_layers)
                n_masked = 0 if dropped is None else int(dropped.sum())
                can_anchor = self._can_anchor(support)
                n_edges = len(edge_maps[0].uv)
                t3 = time.perf_counter()
                res = track(self._ref_levels, dts, hyps, self.cfg.track)
                self.times["tracking"] += time.perf_counter() - t3
                T_wc = orthonormalize(T_kw @ inv(res.T_cr))
                self.motion_rounds = getattr(self, "motion_rounds", 0) + 1
        if full is not None and self.kf.full_ref is not None:
            res, sel_info = self._select(res, frame, all_edges, dts, hyps)
            T_wc = orthonormalize(T_kw @ inv(res.T_cr))
        self.debug = FrameDebug(frame.rgb, edge_maps[0].mask, self._ref_levels[0].P, res.T_cr,
                                frame.levels[0].camera, res.inlier_ratio, False, False, dropped, kept)

        # Lost-frame guard (the paper stops the system instead): a frame that matches too few
        # reference edges gets the constant-motion pose and is never turned into a keyframe,
        # so one bad alignment cannot become the reference for everything after it. "Too few"
        # = few matches AND a pose far from a constant-motion extrapolation of the last good
        # frame (fast but correct motion also lowers the match ratio). The tolerance grows
        # with every held frame, since that extrapolation gets less certain.
        c = self.cfg.keyframe
        k = self.lost_run + 1
        jump = inv(self.T_good @ scale_motion(self.motion_good, k)) @ T_wc
        lost = res.lost or (res.inlier_ratio < c.suspect_ratio and (
            np.linalg.norm(jump[:3, 3]) > k * c.suspect_jump_m or rot_angle_deg(jump[:3, :3]) > k * c.suspect_jump_deg))
        moved = inv(self.T_good) @ T_wc   # speed limit, whatever the match ratio
        dt_good = frame.timestamp - self.t_good
        too_fast = (np.linalg.norm(moved[:3, 3]) > c.max_speed_mps * dt_good
                    or rot_angle_deg(moved[:3, :3]) > c.max_turn_dps * dt_good)
        lost = lost or too_fast
        self.lost_run = self.lost_run + 1 if lost else 0
        self.debug.lost = lost
        coasted = orthonormalize(prev @ motion)
        # Keep coasting on the motion model while lost, and also after max_lost_frames for as
        # long as this frame has too few edges to anchor a keyframe (it would be as weak).
        if lost and (self.lost_run <= c.max_lost_frames or not can_anchor):
            record(self.kf.id, orthonormalize(inv(T_kw) @ coasted), res.inlier_ratio, res.hypothesis, True,
                   False, refused=self.lost_run > c.max_lost_frames, too_fast=too_fast)
            self.velocity = scale_motion(self.velocity, c.coast_damping)
            self.T_prev, self.t_prev = coasted, frame.timestamp
            self.frame_index += 1
            return coasted

        if self.cfg.track.static_weights and not lost:
            self.kf.update_static(res.T_cr, dts[0])   # B6: points that keep matching stay trusted
        frames_since = self.frame_index - self.kf.frame_index
        want_kf = lost or self._sel_force_kf or self._need_keyframe(res, frames_since)
        if want_kf and can_anchor:
            # Re-anchoring after a lost run: start from the coasted pose (what the lost frames
            # got), not from the alignment that was just judged unreliable -> no jump.
            kf = self._new_keyframe(coasted if lost else T_wc, frame, edge_maps, dts, full)
            kf.weak = lost
            self.debug.is_keyframe = True
            # refined by the window optimisation (unless the step was rejected); in background
            # mode the pose the keyframe was created with (the optimised one comes at the join)
            T_wc = self._ref_T_wk
            record(kf.id, np.eye(4), res.inlier_ratio, res.hypothesis, lost, True, weak=lost,
                   ba_rejected=self.mapper.last_rejected, too_fast=too_fast)
        else:
            # A keyframe was due but this frame cannot anchor one: keep tracking the old keyframe
            record(self.kf.id, orthonormalize(inv(res.T_cr)), res.inlier_ratio, res.hypothesis, res.lost, False,
                   refused=want_kf)
        self.motion_good = inv(self.T_prev) @ T_wc if self.lost_run == 0 else np.eye(4)
        self.velocity = self._limit(inv(self.T_prev) @ T_wc, frame.timestamp - self.t_prev) \
            if self.lost_run == 0 else scale_motion(self.velocity, c.coast_damping)
        self.T_good, self.t_good = T_wc, frame.timestamp
        self.T_prev, self.t_prev = T_wc, frame.timestamp
        self.frame_index += 1
        return T_wc

    def trajectory(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """Final poses: every frame expressed through its (window-optimised) keyframe."""
        self.finish()
        stamps = np.array([r.timestamp for r in self.records])
        poses = [self.keyframes[r.kf_id].T_wk @ r.T_kc for r in self.records]
        return stamps, poses
