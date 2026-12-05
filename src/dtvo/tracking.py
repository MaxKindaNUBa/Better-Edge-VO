"""DTVO tracking thread (Yan, Li, Zhou 2022, "Robust and efficient edge-based visual odometry", Sec. 4).

  * DT map of the current frame (Sec. 4.2): Euclidean distance to the nearest edge,
    built from ALL detected edges (every EDGE_* tag), one per pyramid level.
  * 3D-2D edge alignment (Eq. 5-7): reference-keyframe edges are back-projected with
    their depth, warped into the current frame and the residual is the DT value there.
    Huber-robust Gauss-Newton / Levenberg-Marquardt on SE(3).
  * Four initial motion hypotheses (Sec. 4.2): constant, none, half, double motion;
    the one with the lowest energy (Eq. 6) starts the optimisation.
  * Weighted edge alignment (Sec. 4.3, Eq. 8-9): every reference edge pixel gets one of
    5 types from its 3x3 neighbourhood (Fig. 5) and a per-level weight
        w_t^k = (log(N_sum / N_t))^((l - k) / l)
    so dominant edge directions drive coarse levels and rarer ones refine fine levels.
  * Coarse-to-fine over the 3-level pyramid.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

from ..common.dataset import Camera
from ..common.edges import EdgeMap
from ..common.memo import IdentityMemo
from ..common.pool import pool as _img_pool
from ..common.preprocess import FrameLevel, kinect_depth_sigma
from . import kernels as K

try:   # C++ core (src/cpp, built by scripts/build_cpp.sh); DTVO_CPP=0 forces the Python code
    from . import _core
except ImportError:   # not built: everything runs in Python
    _core = None
from .se3 import orthonormalize, se3_exp

N_TYPES = 5
TYPE_HORIZONTAL, TYPE_VERTICAL, TYPE_DIAG_MAIN, TYPE_DIAG_ANTI, TYPE_OTHER = range(N_TYPES)


@dataclass
class TrackConfig:
    huber_px: float = 1.5              # Huber threshold (pixels of DT distance, any level)
    outlier_px: tuple = (6.0, 8.0, 10.0)  # per level: residual above this = outlier (no gradient)
    iterations: tuple = (10, 15, 25)   # per level (0 = full resolution)
    weighted: bool = True              # weighted edge alignment (Sec. 4.3); False = ablation "w/o"
    weight_clip: tuple = (0.5, 4.0)    # "in practice the weight will be within a certain range"
    inlier_px: float = 2.0             # level-0 residual counted as a matched edge
    min_inlier_ratio: float = 0.25     # below this the frame counts as "tracking lost"
    retry_inlier_ratio: float = 0.7    # below this, also optimise from the other hypotheses
    max_ref_points: int = 12000        # level-0 reference points (random subset if more)
    # Occlusion handling for the edge filter (not in the paper): where the current frame's
    # moving-object edges were removed, its DT map has no edges, so a keyframe's static point
    # projected there (now hidden behind the object) would be pulled to some other edge.
    # Such points are left out instead of paying a residual. Margin (full-resolution px) also
    # covers points just outside the mask whose true edge was removed with it.
    occlusion_mask: bool = True
    mask_margin_px: float = 4.0
    # Orientation-aware distance field (Canny-VO style, not in DTVO): one DT per edge-direction
    # bin, built from the edges of that bin and its two neighbours; a reference point reads the DT
    # of its own direction (turned by the in-plane rotation of the motion), so it is not pulled to
    # a nearby edge running the other way. 0 = off (plain DT, the paper).
    oriented_bins: int = 0
    # Joint edge + depth alignment (not in DTVO): keyframe depth points (icp_points per level,
    # outside the masked region) are matched by projection to the current depth surface; their
    # point-to-plane distance in Kinect-noise sigmas (Huber at icp_huber, capped at icp_cap) is
    # added to the edge energy with weight icp_weight (1 = as much say as all edges). 0 = off.
    icp_weight: float = 0.0
    icp_points: int = 3000
    icp_huber: float = 1.5
    icp_cap: float = 8.0
    # Edge selection (EdgeVO style, not in DTVO): which level-0 keyframe edges become reference
    # points. "random" = random subset of max_ref_points (the paper); "grid" = ref_points edges
    # spread over a ref_cells grid, strongest image gradient first within each cell.
    ref_select: str = "random"
    ref_points: int = 6000
    ref_cells: tuple = (16, 12)


# ----------------------------------------------------------------------------- DT maps
@dataclass
class DTMap:
    dist: np.ndarray       # H x W float32, distance (px) to the nearest edge
    gx: np.ndarray         # d dist / du
    gy: np.ndarray         # d dist / dv
    inside: np.ndarray     # H x W bool, valid image content
    camera: Camera
    blocked: np.ndarray | None = None   # H x W bool, edges removed by the edge filter (+ margin)
    vtx: np.ndarray | None = None       # ICP: H x W x 3 back-projected depth of the current frame
    nrm: np.ndarray | None = None       # ICP: H x W x 3 surface normals (0 where unknown)
    odist: np.ndarray | None = None     # bins x H x W per-direction DT (None = plain DT only)
    ogx: np.ndarray | None = None
    ogy: np.ndarray | None = None


_MEMO = IdentityMemo(48)   # per-frame results shared by the DT builds, keyframes and retracks (~5 frames)


def image_gradient(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel gradients of a grey image (computed once per image; read-only result)."""
    def compute():
        g = gray.astype(np.float32)
        return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return _MEMO.get(gray, "sobel", compute)


def edge_orientation(gray: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Direction of the intensity gradient at edge pixels uv, in [0, pi) (polarity ignored).
    Looked up if cache_edge_orientation stored it for all of uv (same values: element-wise)."""
    got = _MEMO.peek(gray, "theta")
    if got is not None:
        img, covered = got
        if covered[uv[:, 1], uv[:, 0]].all():
            return img[uv[:, 1], uv[:, 0]]
    return _edge_orientation(gray, uv)


def _edge_orientation(gray: np.ndarray, uv: np.ndarray) -> np.ndarray:
    gx, gy = image_gradient(gray)
    return np.mod(np.arctan2(gy[uv[:, 1], uv[:, 0]], gx[uv[:, 1], uv[:, 0]]), np.pi)


def cache_edge_orientation(gray: np.ndarray, edges, img: np.ndarray | None = None) -> np.ndarray:
    """Compute (or, with img, store one computed elsewhere) the orientation of every pixel of the
    edge map `edges` (EdgeMap of this grey image), as an image; edge_orientation of any subset of
    these pixels (masked edges, keyframe points) is then a lookup. Returns the image."""
    def compute():
        if img is not None:
            return img, edges.mask
        out = np.zeros(gray.shape, np.float32)
        out[edges.uv[:, 1], edges.uv[:, 0]] = _edge_orientation(gray, edges.uv)
        return out, edges.mask
    return _MEMO.get(gray, "theta", compute)[0]


def edge_strength(gray: np.ndarray, uv: np.ndarray) -> np.ndarray:
    gx, gy = image_gradient(gray)
    return np.hypot(gx[uv[:, 1], uv[:, 0]], gy[uv[:, 1], uv[:, 0]])


def orientation_bin(theta: np.ndarray, bins: int) -> np.ndarray:
    return (np.floor(np.mod(theta, np.pi) / (np.pi / bins)).astype(np.int64)) % bins


def vertex_normal_maps(level: FrameLevel) -> tuple[np.ndarray, np.ndarray]:
    """Back-projected depth and central-difference normals (0 where a neighbour is invalid or
    the surface jumps). Depends on the frame only, so it is computed once per frame level
    (read-only result); per component rather than on H x W x 3 stacks, same arithmetic."""
    if use_cpp():
        c = level.camera
        return _MEMO.get(level, "vtx_nrm", lambda: tuple(_core.vertex_normal_maps(
            level.depth, level.valid.view(np.uint8), float(c.fx), float(c.fy), float(c.cx), float(c.cy))))
    return _MEMO.get(level, "vtx_nrm", lambda: _vertex_normal_maps(level))


def prime_frame_maps(level: FrameLevel, vtx_nrm=None, grad=None):
    """Store vertex_normal_maps(level) / image_gradient(level.gray) computed elsewhere (another
    process, see frontend_mp.py) so they are not computed again."""
    if vtx_nrm is not None:
        _MEMO.get(level, "vtx_nrm", lambda: tuple(vtx_nrm))
    if grad is not None:
        _MEMO.get(level.gray, "sobel", lambda: tuple(grad))


def _vertex_normal_maps(level: FrameLevel) -> tuple[np.ndarray, np.ndarray]:
    cam = level.camera
    h, w = level.depth.shape
    z = np.where(level.valid, level.depth, 0.0).astype(np.float32)
    uu = np.arange(w, dtype=np.float32)[None, :]
    vv = np.arange(h, dtype=np.float32)[:, None]
    X = (uu - cam.cx) / cam.fx * z
    Y = (vv - cam.cy) / cam.fy * z
    V = np.empty((h, w, 3), np.float32)
    V[..., 0], V[..., 1], V[..., 2] = X, Y, z
    # central differences along u (dx) and v (dy), per component
    a = [c[1:-1, 2:] - c[1:-1, :-2] for c in (X, Y, z)]
    b = [c[2:, 1:-1] - c[:-2, 1:-1] for c in (X, Y, z)]
    n0 = a[1] * b[2] - a[2] * b[1]           # cross(dx, dy), as numpy.cross computes it
    n1 = a[2] * b[0] - a[0] * b[2]
    n2 = a[0] * b[1] - a[1] * b[0]
    ln = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
    zc = z[1:-1, 1:-1]
    ok = ((z[1:-1, 2:] > 0) & (z[1:-1, :-2] > 0) & (z[2:, 1:-1] > 0) & (z[:-2, 1:-1] > 0) & (zc > 0)
          & (np.abs(a[2]) < 0.1 * zc) & (np.abs(b[2]) < 0.1 * zc) & (ln > 1e-9))
    lm = np.maximum(ln, 1e-12)
    n0, n1, n2 = n0 / lm, n1 / lm, n2 / lm
    flip = n2 > 0                               # face the camera
    keep = ok & ~flip
    neg = ok & flip
    N = np.zeros((h, w, 3), np.float32)
    for k, c in enumerate((n0, n1, n2)):
        N[1:-1, 1:-1, k] = np.where(keep, c, np.where(neg, -c, 0.0))
    return V, N


# Distance maps are built on the shared image thread pool (common/pool.py): a frame needs up to
# 27 independent maps (3 levels x (1 + 8 directions)). Same arithmetic as one by one.
def _dt_grad(free: np.ndarray):
    """Exact L2 distance transform (Felzenszwalb & Huttenlocher via OpenCV) of the non-zero
    pixels of `free` to the nearest zero pixel, and its gradient."""
    d = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    gy, gx = np.gradient(d)
    return d, gx, gy


def _bin_dt(uv, b, k, bins, od, ogx, ogy):
    """Distance map (and gradient) of the edges of direction bin k and its two neighbours,
    written into layer k of the direction stacks."""
    sel = (b == k) | (b == (k - 1) % bins) | (b == (k + 1) % bins)
    m = np.ones(od.shape[1:], np.uint8)
    m[uv[sel, 1], uv[sel, 0]] = 0
    od[k], ogx[k], ogy[k] = _dt_grad(m)


def _dt_jobs(edge_map: EdgeMap, level: FrameLevel, bins: int, submit):
    jobs = {"plain": submit(_dt_grad, (~edge_map.mask).astype(np.uint8))}
    if bins > 0:
        h, w = edge_map.mask.shape
        od = np.empty((bins, h, w), np.float32)
        ogx, ogy = np.empty_like(od), np.empty_like(od)
        jobs["stacks"] = (od, ogx, ogy)
        b = orientation_bin(edge_orientation(level.gray, edge_map.uv), bins)
        jobs["bins"] = [submit(_bin_dt, edge_map.uv, b, k, bins, od, ogx, ogy) for k in range(bins)]
    return jobs


def _dt_assemble(jobs, level: FrameLevel, bins: int, icp: bool) -> DTMap:
    dist, gx, gy = jobs["plain"].result()
    # Pixels outside the valid image area must not attract points: their distance is computed
    # to edges inside anyway, which is what we want; we just reject projections landing there.
    dt = DTMap(dist, gx.astype(np.float32), gy.astype(np.float32), level.inside, level.camera)
    if icp:
        dt.vtx, dt.nrm = vertex_normal_maps(level)
    if bins > 0:
        for f in jobs["bins"]:
            f.result()
        dt.odist, dt.ogx, dt.ogy = jobs["stacks"]
    return dt


def build_dt_pyramid(edge_maps: list[EdgeMap], levels: list[FrameLevel], bins: int = 0,
                     icp: bool = False) -> list[DTMap]:
    """Distance-transform map of every level (plus one per edge direction bin if bins > 0)."""
    if use_cpp():   # C++: all maps of the frame on worker threads, bit-identical to OpenCV's
        lv = [(e.mask.view(np.uint8), e.uv,
               orientation_bin(edge_orientation(l.gray, e.uv), bins) if bins > 0 else None, bins)
              for e, l in zip(edge_maps, levels)]
        out = []
        for (dist, od), l in zip(_core.dt_pyramid(lv, _CPP_THREADS), levels):
            # no gradient maps: the C++ core samples the gradient from the distances directly;
            # Python code paths build them on demand (ensure_grad)
            dt = DTMap(dist, None, None, l.inside, l.camera)
            dt.odist = od
            if icp:
                dt.vtx, dt.nrm = vertex_normal_maps(l)
            out.append(dt)
        return out
    pool = _img_pool()
    if icp:   # frame-only, independent of the edges: start it alongside the distance maps
        for lvl in levels:
            pool.submit(vertex_normal_maps, lvl)
    jobs = [_dt_jobs(e, l, bins, pool.submit) for e, l in zip(edge_maps, levels)]
    return [_dt_assemble(j, l, bins, icp) for j, l in zip(jobs, levels)]


def icp_terms(Pk: np.ndarray, T: np.ndarray, dt: DTMap, cfg: TrackConfig, with_jac: bool):
    """Point-to-plane residuals (in Kinect sigmas) of keyframe depth points Pk at pose T,
    projective association. Returns (r capped, ok) or (r, ok, J) with J = d r / d left twist."""
    core = _icp_core(Pk, T, dt, cfg)
    if not with_jac:
        return core[0], core[1]
    return core[0], core[1], _icp_jacobian(core)


def _icp_core(Pk: np.ndarray, T: np.ndarray, dt: DTMap, cfg: TrackConfig):
    """icp_terms without the Jacobian: (r, ok, Pc, idx, n, sig, good) - the last five feed
    _icp_jacobian, so a pose whose energy is evaluated can reuse them if it is accepted."""
    Pc = Pk @ T[:3, :3].T + T[:3, 3]
    z = Pc[:, 2]
    cam = dt.camera
    h, w = dt.dist.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(cam.fx * Pc[:, 0] / z + cam.cx)
        v = np.round(cam.fy * Pc[:, 1] / z + cam.cy)
    ok = (z > 0.1) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    ui, vi = u[ok].astype(int), v[ok].astype(int)
    n = dt.nrm[vi, ui].astype(np.float64)
    q = dt.vtx[vi, ui].astype(np.float64)
    good = np.linalg.norm(n, axis=1) > 0.5
    if dt.blocked is not None:
        good &= ~dt.blocked[vi, ui]
    sig = kinect_depth_sigma(np.maximum(q[:, 2], 0.3))
    r_ok = np.einsum("ij,ij->i", n, Pc[ok] - q) / sig
    r = np.full(len(Pk), cfg.icp_cap)
    okk = np.zeros(len(Pk), bool)
    idx = np.flatnonzero(ok)[good]
    r[idx] = np.minimum(np.abs(r_ok[good]), cfg.icp_cap) * np.sign(r_ok[good])
    okk[idx] = np.abs(r_ok[good]) < cfg.icp_cap
    return r, okk, Pc, idx, n, sig, good


def _icp_jacobian(core) -> np.ndarray:
    r, _, Pc, idx, n, sig, good = core
    Pk_len = len(r)
    J = np.zeros((Pk_len, 6))
    nn = np.zeros((Pk_len, 3))
    nn[idx] = n[good] / sig[good, None]
    J[:, :3] = nn
    J[:, 3:] = np.cross(Pc, nn)
    return J


def icp_energy(Pk, T, dt, cfg) -> float:
    if Pk is None or not len(Pk) or dt.nrm is None:
        return 0.0
    r, _ = icp_terms(Pk, T, dt, cfg, False)
    return float(cfg.icp_weight * np.mean(huber_cost(r, cfg.icp_huber)))


def block_dt_pyramid(dts: list[DTMap], drop: np.ndarray, margin_px: float):
    """Mark on every level the image region whose edges the edge filter removed (full-resolution
    mask `drop`, same "any pixel under it" rule as remove_edges_pyramid), grown by the margin."""
    for k, dt in enumerate(dts):
        h, w = dt.dist.shape
        d = drop if drop.shape == (h, w) else cv2.resize(
            drop.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0
        r = int(round(margin_px / 2 ** k))
        if r > 0:
            d = cv2.dilate(d.astype(np.uint8), cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        dt.blocked = d


def blocked_points(P: np.ndarray, T: np.ndarray, dt: DTMap) -> np.ndarray:
    """True for points P (reference frame) that T warps into the DT map's blocked region."""
    out = np.zeros(len(P), bool)
    if dt.blocked is None or not len(P):
        return out
    Pc = P @ T[:3, :3].T + T[:3, 3]
    z = Pc[:, 2]
    h, w = dt.blocked.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(dt.camera.fx * Pc[:, 0] / z + dt.camera.cx)
        v = np.round(dt.camera.fy * Pc[:, 1] / z + dt.camera.cy)
    ok = (z > 0.05) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    out[ok] = dt.blocked[v[ok].astype(int), u[ok].astype(int)]
    return out


def project_and_sample(P: np.ndarray, T: np.ndarray, dt: DTMap, with_grad: bool,
                       theta: np.ndarray | None = None):
    """Warp points P (N x 3, reference frame) by T (ref -> current) and read the DT there.

    Returns Pc (N x 3 in current frame), u, v, valid mask, residual (DT), and the
    DT gradient (gx, gy) if requested (only meaningful where valid).
    theta: edge directions of P in the reference image; with an orientation-aware DT map
    each point reads the DT of its direction, turned by the in-plane rotation of T.
    """
    pr = project(P, T, dt, theta)
    r = sample_dist(dt, pr)
    if not with_grad:
        return pr.Pc, pr.u, pr.v, pr.valid, r
    gx, gy = sample_grad(dt, pr)
    return pr.Pc, pr.u, pr.v, pr.valid, r, gx, gy


@dataclass
class Projection:
    """Reference points warped into a DT map: what sampling the distance and its gradient needs."""
    Pc: np.ndarray
    u: np.ndarray
    v: np.ndarray
    valid: np.ndarray
    b: np.ndarray | None     # direction bin per point (None = plain DT)


def project(P: np.ndarray, T: np.ndarray, dt: DTMap, theta: np.ndarray | None = None) -> Projection:
    """Warp P by T into the DT map: pixel position, validity (in front, inside the sampling
    area, on image content) and, for an oriented map, each point's direction bin (its edge
    direction turned by the in-plane rotation of T). Compiled loops (kernels.py); the NumPy
    reference is the commented expression in each kernel."""
    Pc = P @ T[:3, :3].T + T[:3, 3]
    n = len(Pc)
    cam = dt.camera
    h, w = dt.dist.shape
    u, v, valid = np.empty(n), np.empty(n), np.empty(n, bool)
    K.project_points(np.ascontiguousarray(Pc), float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy),
                     w, h, dt.inside, u, v, valid)
    b = None
    if theta is not None and dt.odist is not None:
        roll = float(np.arctan2(T[1, 0], T[0, 0]))     # in-plane rotation of the image
        b = np.empty(n, np.int64)
        K.orientation_bins(np.ascontiguousarray(theta, dtype=np.float64), roll, dt.odist.shape[0], b)
    return Projection(Pc, u, v, valid, b)


def sample_dist(dt: DTMap, pr: Projection) -> np.ndarray:
    """DT value at every projected point (0 where not valid)."""
    r = np.zeros(len(pr.valid), np.float64)
    if pr.b is None:
        K.sample_plain(dt.dist, pr.u, pr.v, pr.valid, r)
    else:
        K.sample_stack(dt.odist, pr.b, pr.u, pr.v, pr.valid, r)
    return r


def ensure_grad(dt: DTMap):
    """Gradient maps (np.gradient) of a DT map built without them (C++ dt_pyramid)."""
    if dt.gx is None:
        gy, gx = np.gradient(dt.dist)
        dt.gx, dt.gy = gx.astype(np.float32), gy.astype(np.float32)
    if dt.odist is not None and dt.ogx is None:
        ogx, ogy = np.empty_like(dt.odist), np.empty_like(dt.odist)
        for k in range(dt.odist.shape[0]):
            gyk, gxk = np.gradient(dt.odist[k])
            ogx[k], ogy[k] = gxk, gyk
        dt.ogx, dt.ogy = ogx, ogy


def sample_grad(dt: DTMap, pr: Projection) -> tuple[np.ndarray, np.ndarray]:
    """DT gradient at every projected point (0 where not valid)."""
    ensure_grad(dt)
    gx = np.zeros(len(pr.valid))
    gy = np.zeros(len(pr.valid))
    if pr.b is None:
        K.sample_plain2(dt.gx, dt.gy, pr.u, pr.v, pr.valid, gx, gy)
    else:
        K.sample_stack2(dt.ogx, dt.ogy, pr.b, pr.u, pr.v, pr.valid, gx, gy)
    return gx, gy


def dt_point_jacobian(Pc: np.ndarray, gx: np.ndarray, gy: np.ndarray, cam: Camera) -> np.ndarray:
    """d DT(pi(Pc)) / d Pc  (N x 3): DT gradient times the projection Jacobian."""
    x, y, z = Pc[:, 0], Pc[:, 1], Pc[:, 2]
    iz = 1.0 / z
    j = np.empty((len(Pc), 3))
    j[:, 0] = gx * cam.fx * iz
    j[:, 1] = gy * cam.fy * iz
    j[:, 2] = -(gx * cam.fx * x + gy * cam.fy * y) * iz * iz
    return j


def pose_jacobian(Pc: np.ndarray, j3: np.ndarray) -> np.ndarray:
    """Residual Jacobian w.r.t. a left twist (v, w) on the ref->current transform: [j3, Pc x j3]."""
    return np.hstack([j3, np.cross(Pc, j3)])


def huber_weight(r: np.ndarray, k: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))


def huber_cost(r: np.ndarray, k: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= k, 0.5 * a * a, k * (a - 0.5 * k))


# ----------------------------------------------------------------------------- edge types
def edge_types(mask: np.ndarray) -> np.ndarray:
    """Type of every edge pixel from its 3x3 neighbourhood (paper Fig. 5), H x W int8 (-1 off-edge).

      0  left + right neighbours only          (horizontal run)
      1  up + down neighbours only             (vertical run)
      2  up-left + down-right only             (main diagonal)
      3  up-right + down-left only             (anti diagonal)
      4  anything else (ends, corners, junctions, thick edges)
    """
    m = np.pad(mask.astype(np.uint8), 1)
    h, w = mask.shape
    nb = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                nb[(dy, dx)] = m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w].astype(bool)
    count = sum(nb.values(), np.zeros((h, w), np.int32))
    t = np.full((h, w), TYPE_OTHER, np.int8)
    two = count == 2
    t[two & nb[(0, -1)] & nb[(0, 1)]] = TYPE_HORIZONTAL
    t[two & nb[(-1, 0)] & nb[(1, 0)]] = TYPE_VERTICAL
    t[two & nb[(-1, -1)] & nb[(1, 1)]] = TYPE_DIAG_MAIN
    t[two & nb[(-1, 1)] & nb[(1, -1)]] = TYPE_DIAG_ANTI
    t[~mask] = -1
    return t


def type_weights(types: np.ndarray, level: int, top_level: int, clip=(0.5, 4.0)) -> np.ndarray:
    """Eq. 8 per edge type: w_t^k = (log(N_sum / N_t))^((l - k) / l), returned per point."""
    counts = np.bincount(types, minlength=N_TYPES).astype(float)
    n_sum = counts.sum()
    if n_sum == 0:   # no reference points on this level
        return np.zeros(0)
    base = np.log(n_sum / np.maximum(counts, 1.0))
    base = np.clip(base, clip[0], clip[1])
    w_t = base ** ((top_level - level) / top_level) if top_level > 0 else np.ones(N_TYPES)
    return w_t[types]


# ----------------------------------------------------------------------------- reference
@dataclass
class RefLevel:
    P: np.ndarray          # N x 3 points in the keyframe camera frame
    types: np.ndarray      # N edge types
    weights: np.ndarray    # N weights (Eq. 8) for this level
    theta: np.ndarray | None = None   # N edge directions in the keyframe image
    icp_P: np.ndarray | None = None   # keyframe depth points for the ICP term (keyframe camera frame)


def grid_select(uv: np.ndarray, score: np.ndarray, n: int, shape: tuple, cells: tuple) -> np.ndarray:
    """Indices of n points spread over a cells[0] x cells[1] grid: the best-scoring point of every
    cell, then the second best of every cell, ... (deterministic)."""
    if len(uv) <= n:
        return np.arange(len(uv))
    h, w = shape
    cx = np.minimum(uv[:, 0] * cells[0] // w, cells[0] - 1)
    cy = np.minimum(uv[:, 1] * cells[1] // h, cells[1] - 1)
    cell = (cy * cells[0] + cx).astype(np.int64)
    order = np.lexsort((-score, cell))            # by cell, best score first
    first = np.r_[0, np.flatnonzero(np.diff(cell[order])) + 1]
    rank = np.empty(len(uv), np.int64)
    starts = np.repeat(first, np.diff(np.r_[first, len(uv)]))
    rank[order] = np.arange(len(uv)) - starts     # rank of each point within its cell
    pick = np.lexsort((-score, rank))[:n]
    return np.sort(pick)


def make_ref_level(uv: np.ndarray, depth: np.ndarray, types: np.ndarray, cam: Camera,
                   level: int, top_level: int, cfg: TrackConfig, theta: np.ndarray | None = None) -> RefLevel:
    ok = depth > 0
    uv, z, t = uv[ok].astype(np.float64), depth[ok].astype(np.float64), types[ok]
    P = np.column_stack([(uv[:, 0] - cam.cx) / cam.fx * z, (uv[:, 1] - cam.cy) / cam.fy * z, z])
    w = (type_weights(t, level, top_level, cfg.weight_clip) if cfg.weighted
         else np.ones(len(t)))
    return RefLevel(P, t, w, None if theta is None else theta[ok])


# ----------------------------------------------------------------------------- tracker
@dataclass
class TrackResult:
    T_cr: np.ndarray            # reference keyframe -> current frame
    inlier_ratio: float
    type_inliers: np.ndarray    # matched reference edges per type (level 0)
    energy: float
    hypothesis: str
    lost: bool


def visible_points(ref: RefLevel, dt: DTMap, T: np.ndarray) -> np.ndarray:
    """Reference points not hidden behind a removed (moving) object at pose T: all of them
    unless the DT map has a blocked region."""
    return ~blocked_points(ref.P, T, dt)


def level_energy(ref: RefLevel, dt: DTMap, T: np.ndarray, cfg: TrackConfig, level: int,
                 keep: np.ndarray | None = None) -> float:
    """Eq. 9 energy. Points leaving the image or beyond the outlier distance pay the
    outlier cost, so the optimiser cannot lower the energy by pushing points away.
    keep: points to count (occlusion handling); fixed by the caller during an optimisation
    so points cannot escape their cost by sliding into the blocked region."""
    if keep is None:
        keep = visible_points(ref, dt, T)
    th = None if ref.theta is None else ref.theta[keep]
    _, _, _, valid, r = project_and_sample(ref.P[keep], T, dt, with_grad=False, theta=th)
    cap = cfg.outlier_px[level]
    r = np.where(valid, np.minimum(r, cap), cap)
    E = float(np.sum(ref.weights[keep] * huber_cost(r, cfg.huber_px)) / max(len(r), 1))
    if cfg.icp_weight > 0:
        E += icp_energy(ref.icp_P, T, dt, cfg)
    return E


@dataclass
class _LevelState:
    """Everything optimise_level knows about one pose: its energy, and the projections / depth
    residuals it was computed from (reused for the next step's Jacobian if the pose is kept)."""
    E: float
    pr: Projection
    r: np.ndarray
    icp: tuple | None


def _level_state(ref: RefLevel, dt: DTMap, T: np.ndarray, cfg: TrackConfig, level: int,
                 keep: np.ndarray, use_icp: bool) -> _LevelState:
    """level_energy(ref, dt, T, cfg, level, keep), keeping its intermediate results
    (all points are projected once; the energy reads the kept ones, as level_energy does)."""
    pr = project(ref.P, T, dt, ref.theta)
    r_all = sample_dist(dt, pr)
    cap = cfg.outlier_px[level]
    r = np.where(pr.valid[keep], np.minimum(r_all[keep], cap), cap)
    E = float(np.sum(ref.weights[keep] * huber_cost(r, cfg.huber_px)) / max(len(r), 1))
    core = None
    if cfg.icp_weight > 0 and use_icp:
        core = _icp_core(ref.icp_P, T, dt, cfg)
        E += float(cfg.icp_weight * np.mean(huber_cost(core[0], cfg.icp_huber)))
    return _LevelState(E, pr, r_all, core)


def optimise_level(ref: RefLevel, dt: DTMap, T: np.ndarray, cfg: TrackConfig, level: int) -> np.ndarray:
    """Huber-weighted Levenberg-Marquardt on SE(3) at one pyramid level."""
    lam = 1e-4
    keep = visible_points(ref, dt, T)   # fixed for this level (see level_energy)
    cap = cfg.outlier_px[level]
    use_icp = bool(cfg.icp_weight > 0 and ref.icp_P is not None and len(ref.icp_P) and dt.nrm is not None)
    st = _level_state(ref, dt, T, cfg, level, keep, use_icp)
    E = st.E
    for _ in range(cfg.iterations[level]):
        Pc, valid, r = st.pr.Pc, st.pr.valid, st.r
        gx, gy = sample_grad(dt, st.pr)
        use = valid & (r < cap) & keep
        if use.sum() < 12:
            break
        j3 = dt_point_jacobian(Pc[use], gx[use], gy[use], dt.camera)
        J = pose_jacobian(Pc[use], j3)
        w = ref.weights[use] * huber_weight(r[use], cfg.huber_px)
        H = J.T @ (J * w[:, None])
        b = J.T @ (w * r[use])
        if use_icp:
            # same scaling as the energy: edge term is a mean over the kept points
            ri, oki, Ji = st.icp[0], st.icp[1], _icp_jacobian(st.icp)
            s = cfg.icp_weight * max(int(keep.sum()), 1) / len(ref.icp_P)
            wi = huber_weight(ri[oki], cfg.icp_huber) * s
            H = H + Ji[oki].T @ (Ji[oki] * wi[:, None])
            b = b + Ji[oki].T @ (wi * ri[oki])
        improved = False
        for _ in range(5):
            try:
                delta = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), b)
            except np.linalg.LinAlgError:
                break
            T_new = se3_exp(delta) @ T
            st_new = _level_state(ref, dt, T_new, cfg, level, keep, use_icp)
            E_new = st_new.E
            if E_new < E:
                T, E, lam, st = T_new, E_new, max(lam / 4, 1e-7), st_new
                improved = True
                break
            lam *= 10
        if not improved or np.linalg.norm(delta) < 1e-6:
            break
    return T


_CPP_THREADS = int(os.environ.get("DTVO_DT_THREADS", 0)) or min(8, os.cpu_count() or 1)   # distance-map threads


def use_cpp() -> bool:
    return _core is not None and os.environ.get("DTVO_CPP", "1") != "0"


def _cpp_dt(dt: DTMap) -> tuple:
    c = dt.camera
    return (dt.dist, dt.gx, dt.gy, dt.inside.view(np.uint8),
            None if dt.blocked is None else np.ascontiguousarray(dt.blocked).view(np.uint8),
            dt.odist, dt.ogx, dt.ogy, dt.vtx, dt.nrm, float(c.fx), float(c.fy), float(c.cx), float(c.cy))


def _cpp_ref(ref: RefLevel) -> tuple:
    return (ref.P, ref.types, ref.weights, ref.theta, ref.icp_P)


def _cpp_cfg(cfg: TrackConfig) -> dict:
    return {"huber_px": cfg.huber_px, "outlier_px": list(cfg.outlier_px), "iterations": list(cfg.iterations),
            "inlier_px": cfg.inlier_px, "min_inlier_ratio": cfg.min_inlier_ratio,
            "retry_inlier_ratio": cfg.retry_inlier_ratio, "icp_weight": cfg.icp_weight,
            "icp_huber": cfg.icp_huber, "icp_cap": cfg.icp_cap}


def _cpp_result(o: dict) -> TrackResult:
    return TrackResult(o["T_cr"], o["inlier_ratio"], o["type_inliers"], o["energy"], o["hypothesis"], o["lost"])


def track(ref_levels: list[RefLevel], dts: list[DTMap], hypotheses: dict[str, np.ndarray],
          cfg: TrackConfig) -> TrackResult:
    """Coarse-to-fine alignment of the reference keyframe to the current frame."""
    if use_cpp():
        return _cpp_result(_core.track([_cpp_ref(r) for r in ref_levels], [_cpp_dt(d) for d in dts],
                                       list(hypotheses.items()), _cpp_cfg(cfg)))
    return _track_py(ref_levels, dts, hypotheses, cfg)


def _track_py(ref_levels: list[RefLevel], dts: list[DTMap], hypotheses: dict[str, np.ndarray],
              cfg: TrackConfig) -> TrackResult:
    top = len(ref_levels) - 1
    # Sec. 4.2: pick the initial motion with the lowest energy (evaluated at the coarsest level)
    energies = {k: level_energy(ref_levels[top], dts[top], T, cfg, top) for k, T in hypotheses.items()}
    order = sorted(energies, key=energies.get)
    best = None
    for name in order:
        res = _align(ref_levels, dts, hypotheses[name], name, cfg)
        if best is None or res.energy < best.energy:
            best = res
        # Safety net (not in the paper): a poor match usually means the coarse level fell
        # into a wrong basin, so try the remaining hypotheses and keep the lowest energy.
        if best.inlier_ratio >= cfg.retry_inlier_ratio:
            break
    return best


def _align(ref_levels, dts, T, name, cfg) -> TrackResult:
    top = len(ref_levels) - 1
    for lvl in range(top, -1, -1):
        T = optimise_level(ref_levels[lvl], dts[lvl], T, cfg, lvl)
    return evaluate_pose(ref_levels[0], dts[0], orthonormalize(T), name, cfg)


def evaluate_pose(ref: RefLevel, dt0: DTMap, T: np.ndarray, name: str, cfg: TrackConfig) -> TrackResult:
    """Match ratio, per-type matches and energy of level-0 reference points at pose T."""
    if use_cpp():
        return _cpp_result(_core.evaluate_pose(_cpp_ref(ref), _cpp_dt(dt0), T, name, _cpp_cfg(cfg)))
    _, _, _, valid, r = project_and_sample(ref.P, T, dt0, with_grad=False, theta=ref.theta)
    keep = visible_points(ref, dt0, T)
    inl = valid & (r < cfg.inlier_px) & keep
    # match ratio among the points that can be seen (hidden ones cannot match)
    ratio = float(inl.sum() / keep.sum()) if keep.sum() >= 12 else 0.0
    type_inl = np.bincount(ref.types[inl], minlength=N_TYPES)
    return TrackResult(T, ratio, type_inl, level_energy(ref, dt0, T, cfg, 0, keep), name,
                       ratio < cfg.min_inlier_ratio)
