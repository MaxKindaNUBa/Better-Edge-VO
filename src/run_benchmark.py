"""Benchmark: named configurations x 12 fixed sequences, with replayed (cached) detections.

    python -m src.run_benchmark R0_plain E15_cpp ...   run these configurations (--jobs N, default 3)
    python -m src.run_benchmark --list                 show the configurations
    python -m src.run_benchmark --report               rebuild the tables only
    options: --sequences NAME ...  --redo

Every (configuration, sequence) pair is one task; finished tasks are skipped (resume). Tasks run
in forked worker processes. Detections come from src/build_detection_cache.py, so reruns are
byte-identical.

Output under results/bench/
    runs/<config>/<seq>/   metrics.json, trajectory.txt, frames.csv
    leaderboard.csv        one row per (config, sequence), % vs the reference configuration
    groups.csv             per (config, group): mean % change, geometric-mean ATE change
    summary.md             ATE per sequence, median, geometric-mean change, lost %, fps
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")   # 3 jobs x 4 threads on the 20-thread laptop; repeatable sums

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.build_detection_cache import cache_path  # noqa: E402
from src.common.dataset import RGBDSequence  # noqa: E402
from src.detection.cache import CachedDetector  # noqa: E402
from src.detection.masking import MovingObjectMask  # noqa: E402
from src.detection.motion_check import MotionCheck, MotionConfig  # noqa: E402
from src.dtvo.evaluation import evaluate, load_groundtruth, write_tum  # noqa: E402
from src.dtvo.pipeline import prefetched  # noqa: E402
from src.dtvo.system import BEST_MASKED_TRACK, DTVO, DTVOConfig  # noqa: E402

BENCH_DIR = ROOT / "results" / "bench"
RUNS_DIR = BENCH_DIR / "runs"

T, B = "tum/rgbd_dataset_freiburg", "bonn/rgbd_bonn"
BENCH: dict[str, list[str]] = {
    "static": [f"{T}1_desk", f"{T}3_structure_notexture_far", f"{T}3_long_office_household"],
    "low_dynamic": [f"{T}3_sitting_xyz", f"{T}3_sitting_halfsphere"],
    "people_tum": [f"{T}3_walking_xyz", f"{T}3_walking_halfsphere"],
    "people_bonn": [f"{B}_crowd", f"{B}_person_tracking"],
    "objects_bonn": [f"{B}_balloon", f"{B}_moving_obstructing_box", f"{B}_removing_nonobstructing_box"],
}
GROUP_OF = {Path(s).name: g for g, ss in BENCH.items() for s in ss}
SEQ_DIRS = {Path(s).name: ROOT / "datasets" / s for ss in BENCH.values() for s in ss}


@dataclass
class Spec:
    """One configuration. `track` overrides TrackConfig fields of the (paper) DTVOConfig."""
    mask: bool = True           # edge filter (cached detections, prior >= 0.3)
    occlusion: bool = True      # keyframe points hidden behind masked objects left out
    motion: bool = True         # depth motion check
    blobs: bool = True          # ...and masking of undetected moving regions
    det: str = "coco"           # detection cache (detector mode) the masks come from
    cpp: bool | None = None     # True / False = force the C++ core / Python; None = as built
    track: dict = field(default_factory=dict)
    note: str = ""


E15 = dict(track=BEST_MASKED_TRACK)
# R0-R4 run on the Python path, as when the report's results were made (before the C++ core):
# that reproduces them byte for byte; the C++ core rounds slightly differently.
PY = dict(cpp=False)
CONFIGS: dict[str, Spec] = {
    "R0_plain": Spec(mask=False, occlusion=False, motion=False, blobs=False, **PY, note="plain DTVO, all edges"),
    "R1_prior": Spec(occlusion=False, motion=False, blobs=False, **PY, note="mask by class prior only"),
    "R2_prior_occ": Spec(motion=False, blobs=False, **PY, note="R1 + occlusion handling"),
    "R3_motion": Spec(**PY, note="R2 + depth motion check (reference for comparisons)"),
    "R4_motion_noblobs": Spec(blobs=False, **PY, note="R3 without depth blobs (ablation)"),
    "E15_icp0.3_grid4000": Spec(cpp=False, **E15, note="final: R3 + 8-direction DT + ICP 0.3 + grid 4000, Python"),
    "E15_cpp": Spec(cpp=True, **E15, note="final, C++ core"),
    "E15_cpp_fast": Spec(cpp=True, det="coco_fast", **E15, note="final, C++ core, YOLO11n-320 CPU detector"),
    "E15_cpp_fast_int8": Spec(cpp=True, det="coco_fast_int8", **E15, note="final, C++ core, INT8 CPU detector"),
}
BENCHMARK = "R3_motion"
BEST = "E15_icp0.3_grid4000"


def run_task(task: tuple[str, str]) -> dict:
    name, seq_name = task
    import cv2
    cv2.setNumThreads(4)
    spec = CONFIGS[name]
    if spec.cpp is not None:
        os.environ["DTVO_CPP"] = "1" if spec.cpp else "0"
    out = RUNS_DIR / name / seq_name
    out.mkdir(parents=True, exist_ok=True)
    seq_dir = SEQ_DIRS[seq_name]
    try:
        seq = RGBDSequence(seq_dir)
        cfg = DTVOConfig()
        cfg.track.occlusion_mask = spec.occlusion
        for k, v in spec.track.items():
            setattr(cfg.track, k, v)
        masker = None
        if spec.mask:
            det = CachedDetector(cache_path(seq_dir, spec.det))
            if det.n_frames != len(seq):
                raise RuntimeError(f"cache has {det.n_frames} frames, sequence {len(seq)}")
            masker = MovingObjectMask(det, 0.3, cfg.edges,
                                      motion=MotionCheck(MotionConfig(blobs=spec.blobs)) if spec.motion else None)
        vo = DTVO(seq.camera, cfg)
        rows = []
        t0 = time.perf_counter()
        for i, inp in enumerate(prefetched(vo, (seq[k] for k in range(len(seq))), masker)):
            vo.process(inp, masker)
            r = vo.records[-1]
            rows.append([i, f"{r.timestamp:.6f}", r.n_edges, r.n_masked, int(r.is_keyframe), int(r.lost),
                         int(r.too_fast), f"{r.inlier_ratio:.4f}", int(masker.retracked) if masker else 0])
        wall = time.perf_counter() - t0
        stamps, poses = vo.trajectory()
        write_tum(out / "trajectory.txt", stamps, poses)
        with open(out / "frames.csv", "w", newline="") as f:
            csv.writer(f).writerows([["frame", "timestamp", "edges_used", "masked_edges", "is_keyframe", "lost",
                                      "too_fast", "matched_edges", "retracked"], *rows])
        gt_t, gt_T = load_groundtruth(seq_dir / "groundtruth.txt")
        ev = evaluate(stamps, poses, gt_t, gt_T, fit_body="bonn" in seq_name)
        n = len(rows)
        res = {"config": name, "sequence": seq_name, "group": GROUP_OF[seq_name], "frames": n,
               "ate_m": ev.ate_rmse, "ate_max_m": ev.ate_max, "rot_rmse_deg": ev.rot_rmse_deg,
               "rpe_m_per_s": ev.rpe_trans, "rpe_deg_per_s": ev.rpe_rot,
               "lost_pct": 100 * sum(r[5] for r in rows) / n, "too_fast_pct": 100 * sum(r[6] for r in rows) / n,
               "keyframes": len(vo.keyframes), "retracked_pct": 100 * sum(r[8] for r in rows) / n,
               "masked_edges_pct": 100 * sum(r[3] for r in rows) / max(sum(r[2] + r[3] for r in rows), 1),
               "fps": n / wall, "ms_per_frame": {k: 1000 * v / n for k, v in vo.times.items()}, "status": "done"}
    except Exception as e:  # noqa: BLE001
        res = {"config": name, "sequence": seq_name, "group": GROUP_OF[seq_name], "status": "failed",
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- tables
METRICS = ["ate_m", "rpe_m_per_s", "rot_rmse_deg", "rpe_deg_per_s", "lost_pct", "too_fast_pct", "fps"]


def load_results() -> dict[tuple[str, str], dict]:
    out = {}
    for p in RUNS_DIR.glob("*/*/metrics.json"):
        m = json.loads(p.read_text())
        if m.get("status") == "done" and m["config"] in CONFIGS:
            out[(m["config"], m["sequence"])] = m
    return out


def _pct(a, b):
    return None if a is None or b in (None, 0) else 100.0 * (a / b - 1.0)


def _geomean_pct(res, c, base, seqs) -> float | None:
    r = [res[(c, s)]["ate_m"] / res[(base, s)]["ate_m"] for s in seqs if (c, s) in res and (base, s) in res]
    return 100 * (np.exp(np.mean(np.log(r))) - 1) if r else None


def _write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_report() -> None:
    res = load_results()
    if not res:
        print("no finished runs")
        return
    configs = [c for c in CONFIGS if any(k[0] == c for k in res)]
    seqs = list(SEQ_DIRS)
    rows = [{"config": c, "group": GROUP_OF[s], "sequence": s,
             **{k: res[(c, s)].get(k) for k in METRICS},
             **{f"{k}_pct_vs_bench": _pct(res[(c, s)].get(k), res.get((BENCHMARK, s), {}).get(k)) for k in METRICS}}
            for c in configs for s in seqs if (c, s) in res]
    _write_csv(BENCH_DIR / "leaderboard.csv", rows)
    groups = []
    for c in configs:
        for g in [*BENCH, "all"]:
            sel = [r for r in rows if r["config"] == c and g in ("all", r["group"])]
            gs = [s for s in seqs if g in ("all", GROUP_OF[s])]
            row = {"config": c, "group": g, "sequences": len(sel),
                   "ate_geomean_pct_vs_bench": _geomean_pct(res, c, BENCHMARK, gs)}
            for k in METRICS:
                v = [r[f"{k}_pct_vs_bench"] for r in sel if r[f"{k}_pct_vs_bench"] is not None]
                a = [r[k] for r in sel if r[k] is not None]
                row[f"{k}_mean_pct_vs_bench"] = float(np.mean(v)) if v else None
                row[f"{k}_mean"] = float(np.mean(a)) if a else None
            groups.append(row)
    _write_csv(BENCH_DIR / "groups.csv", groups)

    short = {s: s.replace("rgbd_dataset_freiburg", "fr").replace("rgbd_bonn_", "bonn_") for s in seqs}
    fmt = lambda v: "-" if v is None else f"{v:+.0f}%"  # noqa: E731
    lines = ["| config | " + " | ".join(short[s] for s in seqs) +
             f" | n | median | vs {BENCHMARK} | vs {BEST} | lost % | fps |", "|" + "---|" * (len(seqs) + 7)]
    for c in configs:
        done = [res[(c, s)] for s in seqs if (c, s) in res]
        cells = [f"{res[(c, s)]['ate_m']:.3f}" if (c, s) in res else "-" for s in seqs]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {len(done)} | {np.median([d['ate_m'] for d in done]):.3f}"
                     f" | {fmt(_geomean_pct(res, c, BENCHMARK, seqs))} | {fmt(_geomean_pct(res, c, BEST, seqs))}"
                     f" | {np.mean([d['lost_pct'] for d in done]):.1f} | {np.mean([d['fps'] for d in done]):.1f} |")
    table = "\n".join(lines)
    (BENCH_DIR / "summary.md").write_text(f"# ATE RMSE (m) per sequence\n\nReference: {BENCHMARK}. "
                                          f"Final system: {BEST} (Python) / E15_cpp.\n\n{table}\n")
    print(table)
    print(f"\nwrote {BENCH_DIR / 'leaderboard.csv'}, groups.csv and summary.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--sequences", nargs="*", default=None, help="sequence folder names (default: all 12)")
    ap.add_argument("--redo", action="store_true", help="re-run finished tasks")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, v in CONFIGS.items():
            print(f"{k:22s} {v.note}")
        return
    if args.report:
        write_report()
        return
    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown or not args.configs:
        raise SystemExit(f"unknown or no configurations {unknown}; see --list")
    seqs = args.sequences or list(SEQ_DIRS)
    for c in args.configs:
        (RUNS_DIR / c).mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / c / "config.json").write_text(json.dumps({"name": c, **asdict(CONFIGS[c])}, indent=1))
    tasks = [(c, s) for c in args.configs for s in seqs
             if args.redo or not (RUNS_DIR / c / s / "metrics.json").exists()
             or json.loads((RUNS_DIR / c / s / "metrics.json").read_text()).get("status") != "done"]
    tasks.sort(key=lambda t: -len(RGBDSequence(SEQ_DIRS[t[1]])))   # longest first (balance)
    print(f"{len(tasks)} tasks, {args.jobs} jobs", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(args.jobs, maxtasksperchild=1) as pool, \
            open(BENCH_DIR / "log.txt", "a") as log:
        for k, r in enumerate(pool.imap_unordered(run_task, tasks), 1):
            line = (f"[{k}/{len(tasks)}] {r['config']} {r['sequence']}: " + (
                f"ATE {r['ate_m']:.4f} m  RPE {r['rpe_m_per_s']:.4f} m/s  lost {r['lost_pct']:.1f}%  {r['fps']:.1f} fps"
                if r["status"] == "done" else f"FAILED {r['error']}") + f"  ({(time.perf_counter() - t0) / 60:.1f} min)")
            print(line, flush=True)
            log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
            log.flush()
    write_report()


if __name__ == "__main__":
    main()
