"""Masked DTVO (edges of moving objects removed) next to plain DTVO on the same frames.

    frame -> edges -> YOLO-seg (COCO) -> depth cut-out -> objects with P(moving) >= --min-prior
          are masked on every pyramid level -> DTVO tracking + window optimisation on the rest;
          the depth motion check updates P(moving) from the tracked poses (re-track on a change)
    plain DTVO on all edges runs alongside as the baseline (--no-baseline to skip)

Masked DTVO uses the final tracking (8-direction DT maps + depth ICP + grid edge selection,
system.BEST_MASKED_TRACK); plain DTVO keeps the paper's settings. src/run_dtvo.py runs plain
DTVO alone.

Usage (from the project root):
    python -m src.run_masked_dtvo                         -> dataset selector window
    python -m src.run_masked_dtvo datasets/bonn/rgbd_bonn_crowd [more ...]
    python -m src.run_masked_dtvo --all                   -> every sequence under datasets/
    options: --start N --frames N   part of each sequence
             --mode coco|coco_fast|coco_fast_int8   detector (coco_fast*: CPU, OpenVINO)
             --mp                   frame preparation + detector in worker processes
             --min-prior P          mask objects with P(moving) >= P (default 0.3)
             --no-baseline          don't run plain DTVO alongside
             --paper-tracking       masked DTVO with the paper's tracking
             ablations: --no-guard --no-occlusion --no-motion --no-blobs --no-mapping --no-weights
                        --max-speed M/S --max-turn DEG/S (speed limit, default 1.5 / 240)
             --no-show --no-video --out-dir DIR

Every run gets a folder results/<date>_<time>_run_masked_dtvo/ (run_info.json, log.txt,
summary.csv) with per sequence: masked_dtvo_trajectory.txt, baseline_trajectory.txt (TUM
format), masked_dtvo_metrics.json, frames.csv, masked_dtvo_plot.png, masked_dtvo_video.mp4.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # run as a plain file, not via `python -m`
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.dataset import RGBDSequence  # noqa: E402
from src.common.dataset_picker import find_sequences, sequences_from_args_or_gui  # noqa: E402
from src.common.run_dir import RunDir  # noqa: E402
from src.common.video import VideoSink  # noqa: E402
from src.detection.detector import MODE_LABELS, MODES, Detector, IoUTracker  # noqa: E402
from src.detection.masking import MovingObjectMask  # noqa: E402
from src.detection.motion_check import MotionCheck, MotionConfig  # noqa: E402
from src.detection.priors import SUSPECT_THRESHOLD  # noqa: E402
from src.dtvo.evaluation import evaluate, load_groundtruth, write_tum  # noqa: E402
from src.dtvo.frontend_mp import ProcessFrontend, SequenceSource  # noqa: E402
from src.dtvo.pipeline import prefetched  # noqa: E402
from src.dtvo.system import DTVO, DTVOConfig, best_masked_config  # noqa: E402
from src.dtvo.visualise import TrajectoryPanel, compose_video, plot_evaluation, tracking_overlay  # noqa: E402

FRAME_COLS = ["frame", "timestamp", "edges_used", "masked_edges", "x_masked", "detections", "masked_objects",
              "keyframe_id", "is_keyframe", "lost", "too_fast", "matched_edges", "pos_err_m",
              "motion_checked", "retracked", "baseline_lost", "baseline_matched_edges", "baseline_pos_err_m"]


def guard_off(cfg: DTVOConfig):
    """Keyframe guards off (ablation): any frame may anchor a keyframe, nothing is given back,
    every window-optimisation step is kept, no speed limit."""
    c = cfg.keyframe
    c.min_ref_points = c.min_top_points = c.min_cells = 0
    c.unmask_below_prior = 0.0
    cfg.mapping.max_kf_shift_m = cfg.mapping.max_kf_shift_deg = float("inf")
    c.max_speed_mps = c.max_turn_dps = float("inf")
    c.coast_damping = 1.0


def configs(args) -> tuple[DTVOConfig, DTVOConfig]:
    """(masked DTVO config, plain DTVO config) from the command-line switches."""
    cfg = DTVOConfig()
    cfg.mapping.enabled = not args.no_mapping
    cfg.track.weighted = not args.no_weights
    if args.no_guard:
        guard_off(cfg)
    cfg.track.occlusion_mask = not args.no_occlusion   # only matters with an edge filter
    if args.max_speed is not None:
        cfg.keyframe.max_speed_mps = args.max_speed
    if args.max_turn is not None:
        cfg.keyframe.max_turn_dps = args.max_turn
    return (cfg if args.paper_tracking else best_masked_config(cfg)), cfg


def vo_metrics(vo: DTVO, wall: float) -> dict:
    n, st = len(vo.records), vo.mapper.stats
    return {"frames": n, "fps": n / wall, "keyframes": len(vo.keyframes),
            "frames_lost": int(sum(r.lost for r in vo.records)),
            "frames_too_fast": int(sum(r.too_fast for r in vo.records)),
            "keyframes_refused": int(sum(r.kf_refused for r in vo.records)),
            "window_optimisations": st["ba_runs"], "window_optimisations_undone": st["ba_rejected"],
            "objects_given_back": int(sum(r.n_unmasked for r in vo.records)),
            "mean_matched_edges": float(np.mean([r.inlier_ratio for r in vo.records])),
            "ms_per_frame": {k: 1000 * v / n for k, v in vo.times.items()}}


def ev_metrics(ev) -> dict:
    return {"ate_rmse_m": ev.ate_rmse, "ate_max_m": ev.ate_max, "rot_rmse_deg": ev.rot_rmse_deg,
            "start_aligned_rmse_m": ev.start_rmse, "start_aligned_rmse_xyz_m": ev.axis_rmse.tolist(),
            "start_aligned_rmse_roll_pitch_yaw_deg": ev.rpy_rmse.tolist(),
            "rpe_trans_m_per_s": ev.rpe_trans, "rpe_rot_deg_per_s": ev.rpe_rot,
            "gt_path_length_m": ev.gt_length, "gt_body_rotation_compensated_deg": ev.body_rotation_deg}


def print_ev(name: str, ev):
    print(f"{name}:\n  best fit (TUM):  ATE RMSE {ev.ate_rmse:.4f} m, max {ev.ate_max:.4g} m, "
          f"rotation RMSE {ev.rot_rmse_deg:.2f} deg\n  start-aligned:   position RMSE {ev.start_rmse:.4f} m, "
          f"rotation RMSE {ev.start_rot_rmse_deg:.2f} deg\n  RPE per {ev.rpe_delta:g} s: {ev.rpe_trans:.4f} m, "
          f"{ev.rpe_rot:.2f} deg")


def aligned_path(ev, poses, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start-aligned positions of every frame, ground truth there (NaN = none) and the error."""
    xyz = np.array([(ev.anchor @ T)[:3, 3] for T in poses])
    gt = np.full((n, 3), np.nan)
    gt[ev.est_index] = ev.gt_xyz
    return xyz, gt, np.linalg.norm(xyz - gt, axis=1)


def run_sequence(seq_dir: Path, out_dir: Path, detector, args, show: bool, plain: bool):
    """plain: run plain DTVO only (run_dtvo.py); otherwise masked DTVO (+ plain baseline)."""
    seq = RGBDSequence(seq_dir)
    cfg, cfg_plain = configs(args)
    end = len(seq) if args.frames <= 0 else min(len(seq), args.start + args.frames)
    n = end - args.start
    name, prefix = ("DTVO", "dtvo") if plain else ("Masked DTVO", "masked_dtvo")
    print(f"{seq_dir.name}: {len(seq)} frames, running {name} on {args.start}..{end - 1}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fps_video = float(np.clip(round((n - 1) / max(seq.frames[end - 1][0] - seq.frames[args.start][0], 1e-6)), 1, 60))
    overlay_tmp, overlay = out_dir / ".overlay_tmp.mp4", None

    masker = None
    if not plain:
        detector.tracker = IoUTracker()
        masker = MovingObjectMask(detector, args.min_prior, cfg.edges, motion=None if args.no_motion
                                  else MotionCheck(MotionConfig(blobs=not args.no_blobs)))
    vo = DTVO(seq.camera, cfg_plain if plain else cfg)
    base = None if plain or args.no_baseline else DTVO(seq.camera, cfg_plain)
    # frames are prepared (and detected) ahead in a background thread, or with --mp in worker
    # processes; same results either way
    frontend = None
    if args.mp:
        frontend = ProcessFrontend(vo, SequenceSource(str(seq_dir), args.start, end), masker,
                                   None if plain else functools.partial(Detector, args.mode, detector.cfg),
                                   keep_raw=base is not None)
    frames = frontend or prefetched(vo, (seq[k] for k in range(args.start, end)), masker)

    rows, x_masked, classes = [], [], Counter()
    t_vo = t_base = 0.0
    t0 = time.perf_counter()
    for i, inp in zip(range(args.start, end), frames):
        ta = time.perf_counter()
        vo.process(inp, masker)
        tb = time.perf_counter()
        if base is not None:
            base.process(inp.raw)
        t_vo, t_base = t_vo + tb - ta, t_base + time.perf_counter() - tb
        r, rb = vo.records[-1], (base.records[-1] if base is not None else None)
        objects = []
        if masker is not None:
            kept = {masker.layer_det[j] for j in vo.debug.kept_layers}
            objects = [(m.mask, f"#{d.track_id} {d.class_name} P{d.prior:.1f}")
                       for k, (d, m) in enumerate(zip(masker.dets, masker.masks)) if k in kept]
            classes.update(d.class_name for k, d in enumerate(masker.dets) if k in kept)
            if -1 in kept and masker.blobs is not None:
                objects.append((masker.blobs, "depth: moving"))
        x = r.n_masked / max(r.n_edges + r.n_masked, 1)
        x_masked.append(x)
        rows.append([i, f"{r.timestamp:.6f}", r.n_edges, r.n_masked, f"{x:.4f}",
                     len(masker.dets) if masker else 0, len(objects), r.kf_id, int(r.is_keyframe), int(r.lost),
                     int(r.too_fast), f"{r.inlier_ratio:.4f}", "",
                     int(masker.motion_res.checked) if masker else 0, int(masker.retracked) if masker else 0,
                     "" if rb is None else int(rb.lost), "" if rb is None else f"{rb.inlier_ratio:.4f}", ""])
        if not args.no_video:
            img = tracking_overlay(vo.debug, i, len(vo.keyframes), objects=None if plain else objects)
            if overlay is None:   # near-lossless: re-encoded once more when composed
                overlay = VideoSink(overlay_tmp, img.shape[1], img.shape[0], fps_video, crf=12)
            overlay.write(img)
        k = i - args.start + 1
        if k % 50 == 0 or k == n:
            print(f"  {k}/{n}  keyframes {len(vo.keyframes)}  matched edges {100 * r.inlier_ratio:.0f}%"
                  + ("" if plain else f"  masked {100 * x:.0f}% of edges")
                  + ("" if rb is None else f"  | plain DTVO matched {100 * rb.inlier_ratio:.0f}%")
                  + f"  {k / (time.perf_counter() - t0):.1f} fps", flush=True)
    if frontend is not None:
        frontend.close()
    if overlay is not None:
        overlay.close()

    stamps, poses = vo.trajectory()
    write_tum(out_dir / f"{prefix}_trajectory.txt", stamps, poses)
    metrics = {"sequence": seq_dir.name, "frames": n, prefix: vo_metrics(vo, t_vo)}
    if not plain:
        metrics.update(detector=args.mode, min_prior=args.min_prior, masking={
            "x_masked_mean": float(np.mean(x_masked)), "x_masked_max": float(np.max(x_masked)),
            "masked_classes": dict(classes.most_common(10))})
    print(f"\n{name}: {n} frames in {t_vo:.1f} s ({n / t_vo:.1f} fps) | keyframes {len(vo.keyframes)} | "
          f"frames flagged lost {metrics[prefix]['frames_lost']}")
    if base is not None:
        b_stamps, b_poses = base.trajectory()
        write_tum(out_dir / "baseline_trajectory.txt", b_stamps, b_poses)
        metrics["baseline_dtvo"] = vo_metrics(base, t_base)
        print(f"plain DTVO: {n / t_base:.1f} fps | keyframes {len(base.keyframes)} | "
              f"frames flagged lost {metrics['baseline_dtvo']['frames_lost']}")

    gt_xyz = None
    xyz = base_xyz = np.array([T[:3, 3] for T in poses])
    gt_file = seq_dir / "groundtruth.txt"
    if not gt_file.exists():
        print("no groundtruth.txt: skipping evaluation")
    else:
        gt_t, gt_T = load_groundtruth(gt_file)
        bonn = "bonn" in seq_dir.name.lower()
        ev = evaluate(stamps, poses, gt_t, gt_T, fit_body=bonn)
        metrics[prefix].update(ev_metrics(ev))
        print_ev(name, ev)
        xyz, gt_xyz, err = aligned_path(ev, poses, n)
        evs, title = {name: ev}, f"{name} on {seq_dir.name}  -  ATE {100 * ev.ate_rmse:.1f} cm"
        for row, e in zip(rows, err):
            row[FRAME_COLS.index("pos_err_m")] = f"{e:.4f}" if np.isfinite(e) else ""
        if base is not None:
            ev_b = evaluate(b_stamps, b_poses, gt_t, gt_T, fit_body=bonn)
            metrics["baseline_dtvo"].update(ev_metrics(ev_b))
            print_ev("plain DTVO (all edges)", ev_b)
            base_xyz, _, err_b = aligned_path(ev_b, b_poses, n)
            evs["DTVO, all edges"] = ev_b
            title += f" vs {100 * ev_b.ate_rmse:.1f} cm plain DTVO"
            for row, e in zip(rows, err_b):
                row[FRAME_COLS.index("baseline_pos_err_m")] = f"{e:.4f}" if np.isfinite(e) else ""
            change = 100 * (ev.ate_rmse / ev_b.ate_rmse - 1)
            metrics["ate_change_vs_plain_pct"] = change
            print(f"masked vs plain: ATE {change:+.0f}% (negative = better)")
        plot_evaluation(evs, title, out_dir / f"{prefix}_plot.png", show=show)

    with open(out_dir / "frames.csv", "w", newline="") as f:
        csv.writer(f).writerows([FRAME_COLS, *rows])
    if overlay is not None:
        print("composing video ...", flush=True)
        panel = TrajectoryPanel(xyz[:, :2], None if gt_xyz is None else gt_xyz[:, :2], stamps - stamps[0],
                                "Camera path (x-y), live", est_label=name,
                                other_xy=None if base is None else base_xyz[:, :2], other_label="DTVO, all edges")
        compose_video(overlay_tmp, out_dir / f"{prefix}_video.mp4", panel, fps_video)
        overlay_tmp.unlink(missing_ok=True)
    (out_dir / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(f"wrote {out_dir}")


def write_summary(run_dir: Path, prefix: str):
    """summary.csv: ATE, lost frames and speed of every sequence of the run."""
    rows = []
    for p in sorted(run_dir.glob(f"*/{prefix}_metrics.json")):
        m = json.loads(p.read_text())
        a, b = m[prefix], m.get("baseline_dtvo") or {}
        rows.append([m["sequence"], m["frames"], a.get("ate_rmse_m"), b.get("ate_rmse_m"),
                     m.get("masking", {}).get("x_masked_mean"), a["frames_lost"], b.get("frames_lost"),
                     a["fps"], b.get("fps")])
    with open(run_dir / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([["sequence", "frames", "ate_m", "ate_plain_m", "x_masked_mean", "lost",
                                  "lost_plain", "fps", "fps_plain"], *rows])


def main(plain: bool = False):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence", type=Path, nargs="*", default=[], help="sequence folder(s); omit for the selector")
    ap.add_argument("--all", action="store_true", help="every sequence under datasets/")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=0, help="0 = whole sequence")
    ap.add_argument("--mode", default="coco", choices=MODES, help="detector")
    ap.add_argument("--min-prior", type=float, default=SUSPECT_THRESHOLD)
    ap.add_argument("--mp", action="store_true", help="frame preparation + detector in worker processes")
    for flag, text in (("--no-baseline", "don't run plain DTVO alongside"),
                       ("--paper-tracking", "masked DTVO with the paper's tracking"),
                       ("--no-guard", "keyframe guards + speed limit off"),
                       ("--no-occlusion", "no occlusion handling"), ("--no-motion", "no depth motion check"),
                       ("--no-blobs", "motion check without depth blobs"),
                       ("--no-mapping", "no sliding-window optimisation"),
                       ("--no-weights", "no weighted edge alignment"),
                       ("--no-show", "don't open the plot window"), ("--no-video", "don't write the video")):
        ap.add_argument(flag, action="store_true", help=text)
    ap.add_argument("--max-speed", type=float, default=None, help="speed limit, m/s (default 1.5)")
    ap.add_argument("--max-turn", type=float, default=None, help="turn-rate limit, deg/s (default 240)")
    ap.add_argument("--out-dir", type=Path, default=None, help="parent of the run folder (default results/)")
    args = ap.parse_args()

    test = "run_dtvo" if plain else "run_masked_dtvo"
    if args.all:   # an archive next to a folder: the download script is still extracting it
        seqs = [s.path for s in find_sequences()
                if not any(s.path.with_suffix(ext).exists() for ext in (".zip", ".tgz"))]
    else:
        seqs = sequences_from_args_or_gui(args.sequence, f"{test} - select sequences")
    show = not args.no_show and len(seqs) == 1
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    with RunDir(test, args, seqs, args.out_dir) as run:
        detector = None
        if not plain:
            print(f"loading detector: {MODE_LABELS[args.mode]}", flush=True)
            detector = Detector(args.mode)
        for k, seq_dir in enumerate(seqs, 1):
            print(f"\n=== [{k}/{len(seqs)}] {seq_dir.name}", flush=True)
            with run.sequence(seq_dir) as out_dir:
                run_sequence(seq_dir, out_dir, detector, args, show, plain)
        write_summary(run.dir, "dtvo" if plain else "masked_dtvo")
    if show and not run.failed:
        import matplotlib.pyplot as plt
        if plt.get_fignums():
            plt.show()
    if run.failed:
        sys.exit(f"{len(run.failed)} of {len(seqs)} sequences failed: {', '.join(run.failed)}")


if __name__ == "__main__":
    main()
