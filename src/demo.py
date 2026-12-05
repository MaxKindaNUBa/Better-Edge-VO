"""Presentation videos of what the tracker sees.

    python -m src.demo edges  [SEQ]   every edge, coloured by its depth: cyan = reliable depth
                                      (becomes a 3-D reference point), yellow = no depth,
                                      magenta = on a depth jump; depth image alongside
    python -m src.demo moving [SEQ]   edges white, edges on moving objects (YOLO + depth cut-out,
                                      class prior >= --moving-prior) red, objects labelled

    options: --start N --frames N   part of the sequence
             --mode coco|coco_fast|coco_fast_int8   detector (moving)
             --moving-prior P       objects with prior >= P are marked moving (default 0.7: people)
             --scale S              output size = S x camera image (moving, default 2)
             --out path.mp4         default output_videos/<kind>_<sequence>.mp4
Without SEQ the dataset selector opens. Edge statistics are printed at the end.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.dataset import RGBDSequence  # noqa: E402
from src.common.dataset_picker import sequences_from_args_or_gui  # noqa: E402
from src.common.edges import EDGE_DEPTH, EDGE_DEPTH_JUMP, EDGE_NO_DEPTH, detect_edges_pyramid  # noqa: E402
from src.common.preprocess import prepare_frame  # noqa: E402
from src.common.video import VideoSink  # noqa: E402
from src.detection.detector import MODES  # noqa: E402
from src.dtvo.system import DTVOConfig  # noqa: E402

EDGE_COLOURS = {EDGE_DEPTH: (255, 255, 0), EDGE_NO_DEPTH: (0, 220, 255), EDGE_DEPTH_JUMP: (255, 0, 255)}
WHITE, RED, BAR = (235, 235, 235), (72, 73, 227), (24, 24, 24)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, text, org, scale=0.5, thick=1):
    cv2.putText(img, text, org, FONT, scale, (245, 245, 245), thick, cv2.LINE_AA)


def _bars(img, top: str, bottom: str, h: int = 30) -> np.ndarray:
    w = img.shape[1]
    t, b = np.full((h, w, 3), BAR, np.uint8), np.full((h, w, 3), BAR, np.uint8)
    _text(t, top, (10, h - 10))
    _text(b, bottom, (10, h - 10), 0.45)
    return np.vstack([t, img, b])


def edges_frame(frame, em, max_depth: float, k: int) -> tuple[np.ndarray, float]:
    """Edges coloured by depth tag next to the depth image; returns (image, share on depth jumps)."""
    img = (frame.rgb * 0.6).astype(np.uint8)
    for lab, col in EDGE_COLOURS.items():
        img[em.labels == lab] = col
    full = frame.full
    depth = cv2.applyColorMap((np.clip(full.depth / max_depth, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth[~full.valid] = 0
    n = max(len(em.label), 1)
    share = {lab: 100 * float((em.label == lab).sum()) / n for lab in EDGE_COLOURS}
    top = (f"#{k}  edges {len(em.label)}  depth {share[EDGE_DEPTH]:.0f}%  no-depth {share[EDGE_NO_DEPTH]:.0f}%  "
           f"jump {share[EDGE_DEPTH_JUMP]:.0f}%  canny {em.thresholds[0]:.0f}/{em.thresholds[1]:.0f}")
    return _bars(np.hstack([img, depth]), top, "cyan: depth   yellow: no depth   magenta: depth jump"), \
        share[EDGE_DEPTH_JUMP] / 100


def moving_frame(frame, em, filt, s: int, title: str) -> tuple[np.ndarray, float]:
    """Edges (white) with those on moving objects red, at s x size; returns (image, moving share)."""
    img = (frame.rgb * 0.4).astype(np.uint8)
    u, v = em.uv[:, 0], em.uv[:, 1]
    moving = np.array(filt.masked, bool)
    eo = filt.split.edge_object
    on = (eo >= 0) & moving[np.clip(eo, 0, None)] if len(moving) else np.zeros(len(u), bool)
    img[v, u] = WHITE
    img[v[on], u[on]] = RED
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)   # edges s px thick
    for k, (d, m) in enumerate(zip(filt.dets, filt.masks)):
        if not moving[k]:
            continue
        cnts, _ = cv2.findContours(m.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, [c * s for c in cnts], -1, RED, 2, cv2.LINE_AA)
        tag = f"MOVING  {d.class_name} #{d.track_id}  ({int(filt.split.edges_per_object[k]):,} edges)"
        (tw, th), _ = cv2.getTextSize(tag, FONT, 0.6, 2)
        x, y = min(d.box[0] * s, img.shape[1] - tw - 12), max(d.box[1] * s, th + 12)
        cv2.rectangle(img, (x, y - th - 12), (x + tw + 12, y), RED, -1)
        _text(img, tag, (x + 6, y - 7), 0.6, 2)
    share = float(on.mean()) if len(on) else 0.0
    top = f"{title}   edges {len(u):,}   on moving objects {int(on.sum()):,} ({100 * share:.0f}%)"
    return _bars(img, top, "white: static scene edge (used for tracking)   red: edge on a moving object "
                           "(left out of tracking)", 36), share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("edges", "moving"))
    ap.add_argument("sequence", type=Path, nargs="?", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=0, help="0 = whole sequence")
    ap.add_argument("--mode", default="coco", choices=MODES)
    ap.add_argument("--moving-prior", type=float, default=0.7)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    seq_dir = sequences_from_args_or_gui([args.sequence] if args.sequence else [], f"{args.kind} demo")[0]
    seq = RGBDSequence(seq_dir)
    short = seq_dir.name.replace("rgbd_dataset_", "").replace("rgbd_", "")
    out = args.out or PROJECT_ROOT / "output_videos" / f"{args.kind}_{short}.mp4"
    end = len(seq) if args.frames <= 0 else min(len(seq), args.start + args.frames)
    fps = float(np.clip(round((end - args.start - 1) / max(seq.frames[end - 1][0] - seq.frames[args.start][0],
                                                          1e-6)), 1, 60))
    cfg = DTVOConfig()   # the edges DTVO tracks with
    filt = None
    if args.kind == "moving":
        from src.detection.detector import Detector
        from src.detection.masking import MovingObjectMask
        filt = MovingObjectMask(Detector(args.mode), min_prior=args.moving_prior, edges=cfg.edges)
    print(f"{seq_dir.name}: frames {args.start}..{end - 1} -> {out}")
    sink, shares = None, []
    for k in range(args.start, end):
        frame = prepare_frame(seq[k], seq.camera, cfg.prep)
        em = detect_edges_pyramid(frame, cfg.edges)[0]
        if filt is None:
            img, share = edges_frame(frame, em, cfg.prep.max_depth, k)
        else:
            filt(frame, em)
            img, share = moving_frame(frame, em, filt, args.scale, f"{short}   frame {k + 1}/{len(seq)}")
        shares.append(share)
        if sink is None:
            sink = VideoSink(out, img.shape[1], img.shape[0], fps)
        sink.write(img)
        if (k - args.start + 1) % 100 == 0:
            print(f"  {k - args.start + 1}/{end - args.start} frames")
    sink.close()
    sh = 100 * np.array(shares)
    what = "on depth jumps" if filt is None else "on moving objects"
    print(f"wrote {out} ({len(sh)} frames, {fps:.0f} fps); edges {what}: mean {sh.mean():.1f} %, max {sh.max():.1f} %")


if __name__ == "__main__":
    main()
