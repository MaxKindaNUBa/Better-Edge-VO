"""Result video and figure of a DTVO run.

tracking_overlay (one image per frame, while DTVO runs):
    yellow  every edge detected in the current frame (these build the DT map)
    green   keyframe edges re-projected with the tracked pose that land on an edge (< 2 px)
    red     re-projected keyframe edges that land nowhere (blue when masked objects are drawn)
    masked objects: red tint, outline and label; their removed edges red
TrajectoryPanel + compose_video: the overlay next to the x-y path drawn live against ground truth.
plot_evaluation: x-y path, x / y / z and roll / pitch / yaw vs time and a summary, for one or
more estimates of the same sequence.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..common.video import VideoSink
from .system import FrameDebug

EDGE_BGR, MATCH_BGR, MISS_BGR, MISS_MASKED_BGR, OBJ_BGR = (0, 210, 255), (90, 220, 60), (70, 60, 235), \
    (235, 140, 40), (72, 73, 227)
GT_COLOUR = "#52514e"
RUN_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]   # estimates, in order
INK, MUTED, GRID, FAINT = "#0b0b0b", "#6b6a66", "#e4e3df", "#cfcdc6"


def _bar(img, text, y0, y1, ty, scale=0.5):
    cv2.rectangle(img, (0, y0), (img.shape[1], y1), (20, 20, 20), -1)
    cv2.putText(img, text, (8, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def tracking_overlay(dbg: FrameDebug, idx: int, n_keyframes: int, max_points: int = 6000,
                     match_px: float = 2.0, objects: list[tuple[np.ndarray, str]] | None = None) -> np.ndarray:
    """objects: (mask, label) of every masked object, when an edge filter ran."""
    img = (dbg.rgb * 0.55).astype(np.uint8)
    masking = objects is not None
    for m, _ in objects or []:
        img[m] = (0.6 * img[m] + 0.4 * np.array(OBJ_BGR)).astype(np.uint8)
    img[dbg.edge_mask] = EDGE_BGR
    if dbg.dropped is not None:
        img[dbg.dropped] = OBJ_BGR
    h, w = dbg.edge_mask.shape
    matched = 0.0
    if dbg.ref_P is not None and len(dbg.ref_P):
        P = dbg.ref_P[::max(1, int(np.ceil(len(dbg.ref_P) / max_points)))]
        Pc = P @ dbg.T_cr[:3, :3].T + dbg.T_cr[:3, 3]
        Pc = Pc[Pc[:, 2] > 0.05]
        c = dbg.camera
        u = np.round(c.fx * Pc[:, 0] / Pc[:, 2] + c.cx).astype(int)
        v = np.round(c.fy * Pc[:, 1] / Pc[:, 2] + c.cy).astype(int)
        inb = (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
        u, v = u[inb], v[inb]
        hit = cv2.distanceTransform((~dbg.edge_mask).astype(np.uint8), cv2.DIST_L2, 3)[v, u] < match_px
        matched = hit.mean() if len(hit) else 0.0
        for sel, col in ((~hit, MISS_MASKED_BGR if masking else MISS_BGR), (hit, MATCH_BGR)):
            for dv, du in ((0, 0), (0, 1), (1, 0), (1, 1)):   # 2x2 dots survive video compression
                img[v[sel] + dv, u[sel] + du] = col
    for m, label in objects or []:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, OBJ_BGR, 1, cv2.LINE_AA)
        ys, xs = np.nonzero(m)
        if len(xs):
            x, y = int(xs.min()), max(int(ys.min()), 44)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), OBJ_BGR, -1)
            cv2.putText(img, label, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    status = "  LOST" if dbg.lost else ("  NEW KEYFRAME" if dbg.is_keyframe else "")
    masked = ""
    if masking:
        n_drop = 0 if dbg.dropped is None else int(dbg.dropped.sum())
        masked = f"   masked {len(objects)} obj, {100 * n_drop / max(int(dbg.edge_mask.sum()) + n_drop, 1):.0f}% of edges"
    _bar(img, f"frame {idx}   keyframes {n_keyframes}   matched {100 * matched:.0f}%{masked}{status}", 0, 26, 18)
    _bar(img, "yellow: edges used  red: masked objects  green / blue: keyframe edges matched / not" if masking
         else "yellow: detected edges   green: keyframe edges matched   red: not matched",
         h - 24, h, h - 8, 0.4 if masking else 0.45)
    return img


def _style(ax, title=None):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontweight="bold", color=INK)


class TrajectoryPanel:
    """matplotlib x-y plot rendered to an image, extended by one frame per render(i)."""

    def __init__(self, est_xy: np.ndarray, gt_xy: np.ndarray | None, t: np.ndarray, title: str,
                 width: int = 640, height: int = 480, est_label: str = "DTVO",
                 other_xy: np.ndarray | None = None, other_label: str = ""):
        """other_xy: a second estimate drawn for comparison (same frames as est_xy)."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.est, self.gt, self.t, self.other = est_xy, gt_xy, t, other_xy
        self.fig = Figure(figsize=(width / 100, height / 100), dpi=100)
        self.canvas = FigureCanvasAgg(self.fig)
        ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        _style(ax)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel("y (m)", fontsize=9)
        pts = np.vstack([p for p in (est_xy, gt_xy, other_xy) if p is not None])
        pts = pts[np.isfinite(pts).all(1)]
        c, half = (pts.min(0) + pts.max(0)) / 2, max((pts.max(0) - pts.min(0)).max() / 2, 0.05) * 1.12
        ax.set_xlim(c[0] - half * width / height, c[0] + half * width / height)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal", adjustable="box")
        self.gt_line = self.other_line = None
        if gt_xy is not None:
            ax.plot(gt_xy[:, 0], gt_xy[:, 1], color=FAINT, lw=1, zorder=1)   # whole path, faint
            self.gt_line, = ax.plot([], [], color=GT_COLOUR, lw=2, label="Ground truth", zorder=2)
        if other_xy is not None:
            self.other_line, = ax.plot([], [], color=RUN_COLOURS[1], lw=1.6, label=other_label, zorder=3)
        self.est_line, = ax.plot([], [], color=RUN_COLOURS[0], lw=2, label=est_label, zorder=3)
        self.dot, = ax.plot([], [], "o", color=RUN_COLOURS[0], ms=8, mec="white", mew=2, zorder=4)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
        self.info = ax.text(0.01, 0.01, "", transform=ax.transAxes, fontsize=8, color=MUTED)

    def render(self, i: int) -> np.ndarray:
        self.est_line.set_data(self.est[:i + 1, 0], self.est[:i + 1, 1])
        self.dot.set_data(self.est[i:i + 1, 0], self.est[i:i + 1, 1])
        if self.other_line is not None:
            self.other_line.set_data(self.other[:i + 1, 0], self.other[:i + 1, 1])
        text = f"t = {self.t[i]:.1f} s"
        if self.gt_line is not None:
            self.gt_line.set_data(self.gt[:i + 1, 0], self.gt[:i + 1, 1])
            known = np.flatnonzero(np.isfinite(self.gt[:i + 1, 0]))
            if len(known):
                j = known[-1]
                text += f"   position error {100 * np.linalg.norm(self.est[j] - self.gt[j]):.1f} cm"
                if self.other is not None:
                    text += f" (vs {100 * np.linalg.norm(self.other[j] - self.gt[j]):.1f} cm)"
        self.info.set_text(text)
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[:, :, 2::-1].copy()   # RGBA -> BGR


def compose_video(overlay_video: Path, out: Path, panel: TrajectoryPanel, fps: float) -> int:
    """Put the recorded overlay frames and the growing plot side by side."""
    cap = cv2.VideoCapture(str(overlay_video))
    sink, i = None, 0
    while i < len(panel.est):
        ok, left = cap.read()
        if not ok:
            break
        right = panel.render(i)
        if right.shape[0] != left.shape[0]:
            right = cv2.resize(right, (int(right.shape[1] * left.shape[0] / right.shape[0]), left.shape[0]))
        frame = np.hstack([left, right])
        if sink is None:
            sink = VideoSink(out, frame.shape[1], frame.shape[0], fps)
        sink.write(frame)
        i += 1
    cap.release()
    if sink is not None:
        sink.close()
    return i


def plot_evaluation(evs: dict, title: str, out: Path, show: bool):
    """evs: {label: Evaluation}, the first is the main estimate (ground truth is drawn from it)."""
    import sys

    import matplotlib
    if not show and "matplotlib.pyplot" not in sys.modules:   # switching later would close open windows
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, width_ratios=[1.25, 1, 1])
    runs = list(evs.items())
    ev0 = runs[0][1]
    style = {name: dict(color=RUN_COLOURS[k], lw=2 if k == 0 else 1.5) for k, (name, _) in enumerate(runs)}

    ax = fig.add_subplot(gs[0:2, 0])
    ax.plot(ev0.gt_xyz[:, 0], ev0.gt_xyz[:, 1], color=GT_COLOUR, lw=2, label="Ground truth")
    for name, e in runs[::-1]:   # main estimate on top
        ax.plot(e.est_xyz[:, 0], e.est_xyz[:, 1], label=name, **style[name])
    ax.plot(*ev0.gt_xyz[0, :2], "o", color=GT_COLOUR, ms=8, mec="white", mew=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(frameon=False, loc="best")
    _style(ax, "Camera path, top view (x-y), start-aligned")

    ax = fig.add_subplot(gs[2, 0])
    ax.axis("off")
    lines = [f"{name}:  ATE {e.ate_rmse:.4f} m (max {e.ate_max:.3g} m)   rotation {e.rot_rmse_deg:.2f}°\n"
             f"    start-aligned {e.start_rmse:.4f} m   RPE per {e.rpe_delta:g} s {e.rpe_trans:.4f} m, {e.rpe_rot:.2f}°"
             for name, e in runs]
    ax.text(0, 1, "\n".join(lines) + f"\nframes matched to ground truth {ev0.matched}, path {ev0.gt_length:.2f} m",
            transform=ax.transAxes, va="top", color=INK, linespacing=1.6)

    for i, (axis, rot) in enumerate(zip("xyz", ("roll (about x)", "pitch (about y)", "yaw (about z)"))):
        for col, gt, key, unit, err in ((1, ev0.gt_xyz, "est_xyz", "m", "axis_rmse"),
                                        (2, ev0.gt_rpy, "est_rpy", "deg", "rpy_rmse")):
            ax = fig.add_subplot(gs[i, col])
            ax.plot(ev0.t, gt[:, i], color=GT_COLOUR, lw=2, label="Ground truth")
            for name, e in runs[::-1]:
                ax.plot(e.t, getattr(e, key)[:, i], label=name, **style[name])
            ax.set_ylabel(f"{axis} (m)" if col == 1 else "deg")
            rmse = " / ".join(f"{100 * getattr(e, err)[i]:.1f}" if col == 1 else f"{getattr(e, err)[i]:.2f}"
                              for _, e in runs)
            _style(ax, f"Position {axis}   RMSE {rmse} cm" if col == 1 else f"Rotation: {rot}   RMSE {rmse}°")
            if i == 2:
                ax.set_xlabel("time (s)")
        if i == 0:
            fig.axes[-2].legend(frameon=False, loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    if not show:
        plt.close(fig)   # otherwise kept open for plt.show() at the very end
