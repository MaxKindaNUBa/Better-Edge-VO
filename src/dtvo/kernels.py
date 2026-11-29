"""Compiled (Numba) inner loops of the edge alignment: projecting points into a DT map and
sampling it. One pass per point instead of a chain of NumPy temporaries.

Each kernel repeats the NumPy expression it replaces term for term (same operations, same
order, float64 with float32 maps promoted per value, no fast-math, so no fused multiply-add),
which keeps results bit-identical to the NumPy versions in tracking.py. The rotation of the
points (a BLAS matrix product) stays in NumPy.

Compiled on first use and cached next to this file (numba cache=True).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

_OPTS = dict(cache=True, nogil=True, error_model="numpy")


@njit(**_OPTS)
def project_points(Pc, fx, fy, cx, cy, w, h, inside, u, v, valid):
    """u, v = pinhole projection of Pc; valid = in front (z > 5 cm), inside the bilinear
    sampling area and on real image content (inside, at the rounded pixel)."""
    lim_u = w - 1.001
    lim_v = h - 1.001
    for i in range(Pc.shape[0]):
        z = Pc[i, 2]
        ui = fx * Pc[i, 0] / z + cx
        vi = fy * Pc[i, 1] / z + cy
        u[i] = ui
        v[i] = vi
        ok = (z > 0.05) and (ui >= 0) and (vi >= 0) and (ui < lim_u) and (vi < lim_v)
        if ok:
            ok = inside[int(np.rint(vi)), int(np.rint(ui))]
        valid[i] = ok


@njit(**_OPTS)
def orientation_bins(theta, roll, bins, out):
    """floor(mod(theta + roll, pi) / (pi / bins)) % bins, with numpy.mod's float semantics."""
    step = np.pi / bins
    for i in range(theta.shape[0]):
        x = theta[i] + roll
        m = np.fmod(x, np.pi)
        if m != 0.0:
            if (m < 0.0) != (np.pi < 0.0):
                m += np.pi
        else:
            m = 0.0
        out[i] = np.int64(math.floor(m / step)) % bins


@njit(**_OPTS)
def _bilin(img, ui, vi):
    u0 = np.int32(math.floor(ui))
    v0 = np.int32(math.floor(vi))
    a = ui - u0
    b = vi - v0
    return ((1 - a) * (1 - b) * img[v0, u0] + a * (1 - b) * img[v0, u0 + 1]
            + (1 - a) * b * img[v0 + 1, u0] + a * b * img[v0 + 1, u0 + 1])


@njit(**_OPTS)
def _bilin_stack(st, k, ui, vi):
    u0 = np.int32(math.floor(ui))
    v0 = np.int32(math.floor(vi))
    a = ui - u0
    c = vi - v0
    return ((1 - a) * (1 - c) * st[k, v0, u0] + a * (1 - c) * st[k, v0, u0 + 1]
            + (1 - a) * c * st[k, v0 + 1, u0] + a * c * st[k, v0 + 1, u0 + 1])


@njit(**_OPTS)
def sample_plain(img, u, v, valid, out):
    for i in range(u.shape[0]):
        if valid[i]:
            out[i] = _bilin(img, u[i], v[i])


@njit(**_OPTS)
def sample_plain2(img1, img2, u, v, valid, out1, out2):
    for i in range(u.shape[0]):
        if valid[i]:
            out1[i] = _bilin(img1, u[i], v[i])
            out2[i] = _bilin(img2, u[i], v[i])


@njit(**_OPTS)
def sample_stack(st, b, u, v, valid, out):
    for i in range(u.shape[0]):
        if valid[i]:
            out[i] = _bilin_stack(st, b[i], u[i], v[i])


@njit(**_OPTS)
def sample_stack2(st1, st2, b, u, v, valid, out1, out2):
    for i in range(u.shape[0]):
        if valid[i]:
            out1[i] = _bilin_stack(st1, b[i], u[i], v[i])
            out2[i] = _bilin_stack(st2, b[i], u[i], v[i])
