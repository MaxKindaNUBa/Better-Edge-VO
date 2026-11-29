"""Benchmark: named configurations x a fixed set of sequences, with replayed (cached) detections.

    conda run -n 312ml python -m src.run_benchmark R0_plain R3_motion ...   run these configurations
    conda run -n 312ml python -m src.run_benchmark --list                   show the registry
    conda run -n 312ml python -m src.run_benchmark --report                 rebuild the tables only
    options: --jobs N (default 3)  --sequences SEQ_NAME ...  --redo

Every (configuration, sequence) pair is one task; finished tasks are skipped (resume), so
the same command can be re-run after an interruption. Tasks run in forked worker processes
(one per task), so code edited while a sweep runs does not leak into it.

Output under results/bench/
    det_cache/coco/<seq>.npz          detections (src/build_detection_cache.py)
    runs/<config>/<seq>/              metrics.json, trajectory.txt, frames.csv
    runs/<config>/config.json         the configuration's settings
    leaderboard.csv                   one row per (config, sequence), % vs the benchmark run
    groups.csv                        per (config, group): mean % change, geometric-mean ATE ratio
    log.txt                           one line per finished task

The benchmark run every other run is compared with is BENCHMARK (the masked DTVO of the
current code: class-prior masks + occlusion handling + depth motion check).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")   # 3 jobs x 4 threads on the 20-thread laptop; repeatable sums

import argparse  # noqa: E402
import copy  # noqa: E402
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
from src.dtvo.system import DTVO, DTVOConfig  # noqa: E402

BENCH_DIR = ROOT / "results" / "bench"
RUNS_DIR = BENCH_DIR / "runs"

T, B = "tum/rgbd_dataset_freiburg", "bonn/rgbd_bonn"
# Fixed benchmark set: static + moving scenes (bonn_static and the long fr2 sequences left out)
BENCH: dict[str, list[str]] = {
    "static": [f"{T}1_desk", f"{T}3_structure_notexture_far", f"{T}3_long_office_household"],
    "low_dynamic": [f"{T}3_sitting_xyz", f"{T}3_sitting_halfsphere"],
    "people_tum": [f"{T}3_walking_xyz", f"{T}3_walking_halfsphere"],
    "people_bonn": [f"{B}_crowd", f"{B}_person_tracking"],
    "objects_bonn": [f"{B}_balloon", f"{B}_moving_obstructing_box", f"{B}_removing_nonobstructing_box"],
}
GROUP_OF = {Path(s).name: g for g, ss in BENCH.items() for s in ss}
SEQ_DIRS = {Path(s).name: ROOT / "datasets" / s for ss in BENCH.values() for s in ss}


# ----------------------------------------------------------------------------- configurations
@dataclass
class Spec:
    """One configuration. `set` holds dotted overrides applied to the config objects:
    track.* / keyframe.* / mapping.* / edges.* -> DTVOConfig, motion.* -> MotionConfig,
    masker.* -> MovingObjectMask keyword arguments."""
    mask: bool = True           # edge filter (cached COCO detections, prior >= 0.3)
    occlusion: bool = True      # keyframe points hidden behind masked objects left out
    motion: bool = True         # depth motion check (step 8)
    blobs: bool = True          # ...and masking of undetected moving regions
    det: str = "coco"           # detection cache (detector mode) the masks come from
    set: dict = field(default_factory=dict)
    note: str = ""

    def plus(self, note: str = "", **overrides) -> "Spec":
        s = copy.deepcopy(self)
        s.set.update({k.replace("__", "."): v for k, v in overrides.items()})
        s.note = note
        return s


R3 = Spec(note="masked DTVO, current code: prior masks + occlusion + motion check (BENCHMARK)")
CONFIGS: dict[str, Spec] = {
    "R0_plain": Spec(mask=False, occlusion=False, motion=False, blobs=False, note="plain DTVO, all edges"),
    "R1_prior": Spec(occlusion=False, motion=False, blobs=False, note="mask by class prior only"),
    "R2_prior_occ": Spec(motion=False, blobs=False, note="R1 + occlusion handling"),
    "R3_motion": R3,
    "R4_motion_noblobs": Spec(blobs=False, note="R3 without depth blobs"),
    "R3_repeat": R3.plus("identical to R3: determinism check (must match R3 exactly)"),
}
BENCHMARK = "R3_motion"
BEST = "E15_icp0.3_grid4000"   # best masked setup = src.dtvo.system.BEST_MASKED_TRACK

# Tiers of fixes (A/B tables). Each fix has variants; a tier runs champion + each variant, then
# (--combine) champion + the best variant of every fix of the tier. The champion of a tier is
# the candidate with the lowest geometric-mean ATE change vs the benchmark over all sequences;
# tier 1 starts from the best masked reference (R1-R4).
TIERS: dict[int, dict[str, dict[str, dict]]] = {
    1: {"A1a": {"T1_A1a_8bins": {"track.oriented_bins": 8},
                "T1_A1a_4bins": {"track.oriented_bins": 4}},
        "A1b": {"T1_A1b_t_both": {"track.robust": "t", "mapping.robust": "t"},
                "T1_A1b_t_track": {"track.robust": "t"}}},
    2: {"A2": {"T2_A2_appearance": {"track.appearance": True}},
        "A4": {"T2_A4a_jumpside": {"edges.jump_side": True},
               "T2_A4b_jumpside_dropocc": {"edges.jump_side": True, "edges.drop_occluded": True}},
        "B9": {"T2_B9_bridge5": {"masker.bridge_frames": 5}}},
    3: {"B6": {"T3_B6a_static": {"track.static_weights": True},
               "T3_B6b_static_soft": {"track.static_weights": True, "track.soft_below": 0.9}},
        "A3": {"T3_A3_icp0.3": {"track.icp_weight": 0.3},
               "T3_A3_icp1.0": {"track.icp_weight": 1.0}}},
    4: {"B7": {"T4_B7a_iter3": {"track.motion_iters": 3},
               "T4_B7b_iter3_changed": {"track.motion_iters": 3, "motion.blob_from": "changed"}}},
}
TIERS_FILE = Path(__file__).resolve().parents[1] / "results" / "bench" / "tiers.json"


def _register_tiers():
    """Re-create the tier configurations recorded so far (base champion + deltas)."""
    if not TIERS_FILE.exists():
        return
    for t, rec in sorted(json.loads(TIERS_FILE.read_text()).items(), key=lambda kv: int(kv[0])):
        base = CONFIGS[rec["base"]]
        for name, delta in rec["configs"].items():
            sp = copy.deepcopy(base)
            sp.set.update(delta)
            sp.note = f"tier {t}: {rec['base']} + {delta}"
            CONFIGS[name] = sp


# Side experiments on top of a tier configuration: (name, base, overrides, note)
EXTRA = [
    ("S1_select_always", "T1_A1a_8bins", {"track.select": "always"},
     "8 bins + plain-vs-masked selection every frame (depth judge)"),
    ("S2_select_weak", "T1_A1a_8bins", {"track.select": "weak"},
     "8 bins + selection only when the masked tracking is weak (match < 0.7 or lost)"),
    ("S4_select_always_kf", "T1_A1a_8bins", {"track.select": "always", "track.select_kf": True},
     "S1 + a frame where plain's pose replaces a weak masked one becomes a keyframe at once"),
    ("S5_select_weak_kf", "T1_A1a_8bins", {"track.select": "weak", "track.select_kf": True},
     "S2 + a frame where plain's pose replaces a weak masked one becomes a keyframe at once"),
    # 1 = joint edge + depth (point-to-plane ICP) alignment (REVO-style), 5 = edge selection (EdgeVO-style)
    ("E1_icp0.3", "T1_A1a_8bins", {"track.icp_weight": 0.3}, "8 bins + depth ICP term, weight 0.3"),
    ("E1_icp1.0", "T1_A1a_8bins", {"track.icp_weight": 1.0}, "8 bins + depth ICP term, weight 1.0"),
    ("E5_grid4000", "T1_A1a_8bins", {"track.ref_select": "grid", "track.ref_points": 4000},
     "8 bins + grid edge selection, 4000 reference edges"),
    ("E5_grid8000", "T1_A1a_8bins", {"track.ref_select": "grid", "track.ref_points": 8000},
     "8 bins + grid edge selection, 8000 reference edges"),
    ("E15_icp0.3_grid4000", "T1_A1a_8bins",
     {"track.icp_weight": 0.3, "track.ref_select": "grid", "track.ref_points": 4000},
     "8 bins + best of #1 (ICP 0.3) + best of #5 (grid 4000)"),
    ("E15_cpp", "T1_A1a_8bins", {"track.icp_weight": 0.3, "track.ref_select": "grid", "track.ref_points": 4000},
     "E15 settings, run through the C++ core (results differ from the Python E15 only by rounding)"),
    ("E15_cpp_fast", "T1_A1a_8bins", {"track.icp_weight": 0.3, "track.ref_select": "grid", "track.ref_points": 4000,
                                       "spec.det": "coco_fast"},
     "E15 (C++ core) with the CPU detector coco_fast: YOLO11n-seg, 320 px, OpenVINO"),
    ("E15_cpp_fast_int8", "T1_A1a_8bins", {"track.icp_weight": 0.3, "track.ref_select": "grid", "track.ref_points": 4000,
                                            "spec.det": "coco_fast_int8"},
     "E15 (C++ core) with the INT8 CPU detector coco_fast_int8"),
    ("S3_B6b_soft", "T1_A1a_8bins", {"track.static_weights": True, "track.soft_below": 0.9},
     "8 bins + soft masks: objects with P(moving) < 0.9 kept at low static weight (B6b)"),
]


def _register_extra():
    for name, base, delta, note in EXTRA:
        if base in CONFIGS:
            sp = copy.deepcopy(CONFIGS[base])
            for k, v in delta.items():   # "spec.<field>" sets a Spec field, the rest are config overrides
                if k.startswith("spec."):
                    setattr(sp, k[5:], v)
                else:
                    sp.set[k] = v
            sp.note = note
            CONFIGS[name] = sp


def geomean_vs_bench(name: str, res: dict) -> float | None:
    seqs = list(SEQ_DIRS)
    r = [res[(name, q)]["ate_m"] / res[(BENCHMARK, q)]["ate_m"] for q in seqs
         if (name, q) in res and (BENCHMARK, q) in res]
    return float(np.exp(np.mean(np.log(r)))) if len(r) == len(seqs) else None


def champion(candidates: list[str]) -> str:
    res = load_results()
    scores = {c: geomean_vs_bench(c, res) for c in candidates}
    missing = [c for c, v in scores.items() if v is None]
    if missing:
        raise SystemExit(f"not finished on all sequences: {missing}")
    for c, v in sorted(scores.items(), key=lambda kv: kv[1]):
        print(f"  {c:28s} geometric-mean ATE vs benchmark {100 * (v - 1):+.1f}%")
    return min(scores, key=scores.get)


def plan_tier(tier: int, combine: bool) -> list[str]:
    """Register (and record) the configurations of a tier; returns their names."""
    rec = json.loads(TIERS_FILE.read_text()) if TIERS_FILE.exists() else {}
    key = str(tier)
    if key not in rec:
        prev = rec.get(str(tier - 1))
        cands = ["R1_prior", "R2_prior_occ", "R3_motion", "R4_motion_noblobs"] if prev is None else \
            [prev["base"], *prev["configs"]]
        print(f"tier {tier}: choosing the champion among {cands}")
        rec[key] = {"base": champion(cands), "configs": {}}
        print(f"tier {tier}: champion = {rec[key]['base']}")
    base = rec[key]["base"]
    if combine:
        res = load_results()
        delta, parts = {}, []
        for fix, variants in TIERS[tier].items():
            best = min(variants, key=lambda v: geomean_vs_bench(v, res) or np.inf)
            delta.update(variants[best])
            parts.append(best)
        name = f"T{tier}_combined"
        rec[key]["configs"][name] = delta
        rec[key]["combined_from"] = parts
        names = [name]
    else:
        names = []
        for variants in TIERS[tier].values():
            for v, d in variants.items():
                rec[key]["configs"][v] = d
                names.append(v)
    TIERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    TIERS_FILE.write_text(json.dumps(rec, indent=1))
    _register_tiers()
    return names


def build_configs(spec: Spec) -> tuple[DTVOConfig, MotionConfig, dict]:
    cfg, mcfg, mkw = DTVOConfig(), MotionConfig(blobs=spec.blobs), {}
    cfg.track.occlusion_mask = spec.occlusion
    for key, v in spec.set.items():
        part, name = key.split(".", 1)
        if part == "masker":
            mkw[name] = v
            continue
        obj = mcfg if part == "motion" else getattr(cfg, part)
        if not hasattr(obj, name):
            raise KeyError(f"unknown setting {key}")
        setattr(obj, name, v)
    return cfg, mcfg, mkw


# ----------------------------------------------------------------------------- one task
def frame_step_stats(stamps, poses, gt_t, gt_T, max_dt=0.02) -> dict:
    """Frame-to-frame motion vs ground truth: median translation error (cm) and the mean
    per-axis correlation of estimated and true steps (1 = steps right, ~0 = jitter)."""
    gt_t = np.asarray(gt_t)
    idx = np.clip(np.searchsorted(gt_t, stamps), 1, len(gt_t) - 1)
    idx = np.where(np.abs(gt_t[idx - 1] - stamps) < np.abs(gt_t[idx] - stamps), idx - 1, idx)
    ok = np.abs(gt_t[idx] - stamps) <= max_dt
    de, dg = [], []
    for i in range(1, len(poses)):
        if ok[i] and ok[i - 1]:
            de.append((np.linalg.inv(poses[i - 1]) @ poses[i])[:3, 3])
            dg.append((np.linalg.inv(gt_T[idx[i - 1]]) @ gt_T[idx[i]])[:3, 3])
    de, dg = np.array(de), np.array(dg)
    if len(de) < 10:
        return {"step_err_cm": None, "step_corr": None}
    corr = [np.corrcoef(de[:, j], dg[:, j])[0, 1] for j in range(3)]
    return {"step_err_cm": float(100 * np.median(np.linalg.norm(de - dg, axis=1))),
            "step_corr": float(np.nanmean(corr))}


def run_task(task: tuple[str, str]) -> dict:
    name, seq_name = task
    import cv2
    cv2.setNumThreads(4)
    spec = CONFIGS[name]
    out = RUNS_DIR / name / seq_name
    out.mkdir(parents=True, exist_ok=True)
    seq_dir = SEQ_DIRS[seq_name]
    try:
        seq = RGBDSequence(seq_dir)
        cfg, mcfg, mkw = build_configs(spec)
        masker = None
        if spec.mask:
            det = CachedDetector(cache_path(seq_dir, spec.det))
            if det.n_frames != len(seq):
                raise RuntimeError(f"cache has {det.n_frames} frames, sequence {len(seq)}")
            masker = MovingObjectMask(det, 0.3, cfg.edges, motion=MotionCheck(mcfg) if spec.motion else None,
                                      **mkw)
        vo = DTVO(seq.camera, cfg)
        rows = []
        t0 = time.perf_counter()
        # frames are loaded and prepared one or two ahead in a background thread (same results)
        for i, inp in enumerate(prefetched(vo, (seq[k] for k in range(len(seq))), masker)):
            vo.process(inp, masker)
            r = vo.records[-1]
            m = masker.motion_res if masker is not None else None
            rows.append([i, f"{r.timestamp:.6f}", r.n_edges, r.n_masked, int(r.is_keyframe), int(r.lost),
                         int(r.too_fast), f"{r.inlier_ratio:.4f}",
                         int(masker.retracked) if masker is not None else 0,
                         int(m.checked) if m is not None else 0,
                         sum(masker.masked) if masker is not None else 0,
                         r.selected, f"{r.sel_cost_masked:.4f}", f"{r.sel_cost_plain:.4f}"])
        wall = time.perf_counter() - t0
        stamps, poses = vo.trajectory()
        write_tum(out / "trajectory.txt", stamps, poses)
        with open(out / "frames.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "timestamp", "edges_used", "masked_edges", "is_keyframe", "lost", "too_fast",
                        "matched_edges", "retracked", "motion_checked", "masked_objects",
                        "selected", "sel_cost_masked", "sel_cost_plain"])
            w.writerows(rows)
        gt_t, gt_T = load_groundtruth(seq_dir / "groundtruth.txt")
        ev = evaluate(stamps, poses, gt_t, gt_T, fit_body="bonn" in seq_name)
        n = len(rows)
        res = {"config": name, "sequence": seq_name, "group": GROUP_OF[seq_name], "frames": n,
               "ate_m": ev.ate_rmse, "ate_max_m": ev.ate_max, "rot_rmse_deg": ev.rot_rmse_deg,
               "rpe_m_per_s": ev.rpe_trans, "rpe_deg_per_s": ev.rpe_rot,
               "start_rmse_m": ev.start_rmse,
               **frame_step_stats(np.asarray(stamps), poses, gt_t, gt_T),
               "lost_pct": 100 * sum(r[5] for r in rows) / n, "too_fast_pct": 100 * sum(r[6] for r in rows) / n,
               "keyframes": len(vo.keyframes), "retracked_pct": 100 * sum(r[8] for r in rows) / n,
               "masked_edges_pct": 100 * sum(r[3] for r in rows) / max(sum(r[2] + r[3] for r in rows), 1),
               "judged_pct": 100 * sum(r[11] != "" for r in rows) / n,
               "plain_picked_pct": 100 * sum(r[11] == "plain" for r in rows) / n,
               "fps": n / wall, "ms_per_frame": {k: 1000 * v / n for k, v in vo.times.items()},
               "status": "done"}
    except Exception as e:  # noqa: BLE001
        res = {"config": name, "sequence": seq_name, "group": GROUP_OF[seq_name], "status": "failed",
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- tables
METRICS = ["ate_m", "rpe_m_per_s", "rot_rmse_deg", "rpe_deg_per_s", "step_err_cm", "step_corr",
           "lost_pct", "too_fast_pct", "fps"]


def load_results() -> dict[tuple[str, str], dict]:
    out = {}
    for p in RUNS_DIR.glob("*/*/metrics.json"):
        m = json.loads(p.read_text())
        if m.get("status") == "done":
            out[(m["config"], m["sequence"])] = m
    return out


def pct(a, b):
    return None if a is None or b in (None, 0) else 100.0 * (a / b - 1.0)


def write_report() -> None:
    res = load_results()
    configs = [c for c in CONFIGS if any(k[0] == c for k in res)]
    seqs = list(SEQ_DIRS)
    rows = []
    for c in configs:
        for s in seqs:
            m, b = res.get((c, s)), res.get((BENCHMARK, s))
            if m is None:
                continue
            row = {"config": c, "group": GROUP_OF[s], "sequence": s}
            for k in METRICS:
                row[k] = m.get(k)
                row[f"{k}_pct_vs_bench"] = pct(m.get(k), b.get(k)) if b else None
            rows.append(row)
    if not rows:
        print("no finished runs")
        return
    with open(BENCH_DIR / "leaderboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    grows = []
    for c in configs:
        for g in [*BENCH, "all"]:
            sel = [r for r in rows if r["config"] == c and (g == "all" or r["group"] == g)]
            ratios = [1 + r["ate_m_pct_vs_bench"] / 100 for r in sel if r["ate_m_pct_vs_bench"] is not None]
            grow = {"config": c, "group": g, "sequences": len(sel),
                    "ate_geomean_pct_vs_bench": 100 * (np.exp(np.mean(np.log(ratios))) - 1) if ratios else None}
            for k in METRICS:
                v = [r[f"{k}_pct_vs_bench"] for r in sel if r[f"{k}_pct_vs_bench"] is not None]
                grow[f"{k}_mean_pct_vs_bench"] = float(np.mean(v)) if v else None
                a = [r[k] for r in sel if r[k] is not None]
                grow[f"{k}_mean"] = float(np.mean(a)) if a else None
            grows.append(grow)
    with open(BENCH_DIR / "groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grows[0]))
        w.writeheader()
        w.writerows(grows)
    # console: ATE (m) per sequence and geometric-mean % vs benchmark per group
    short = {s: s.replace("rgbd_dataset_freiburg", "fr").replace("rgbd_bonn_", "bonn_") for s in seqs}
    print(f"\nATE RMSE (m); benchmark = {BENCHMARK}")
    print(f"{'sequence':38s}" + "".join(f"{c[:12]:>13s}" for c in configs))
    for s in seqs:
        print(f"{short[s]:38s}" + "".join(
            f"{res[(c, s)]['ate_m']:13.3f}" if (c, s) in res else f"{'-':>13s}" for c in configs))
    print("\nATE, geometric mean % vs benchmark (negative = better)")
    print(f"{'group':38s}" + "".join(f"{c[:12]:>13s}" for c in configs))
    for g in [*BENCH, "all"]:
        vals = {r["config"]: r["ate_geomean_pct_vs_bench"] for r in grows if r["group"] == g}
        print(f"{g:38s}" + "".join(f"{vals[c]:+13.1f}" if vals.get(c) is not None else f"{'-':>13s}"
                                    for c in configs))
    write_summary(res, configs, seqs, short)
    print(f"\nwrote {BENCH_DIR / 'leaderboard.csv'}, groups.csv and summary.md")


def write_summary(res, configs, seqs, short) -> None:
    """summary.md: one row per configuration, ATE (m) on every sequence, geometric-mean ATE change
    vs the benchmark and vs the best masked setup, mean lost % and fps ("-" = not run; the
    "vs" columns cover only the sequences that configuration finished)."""
    def gm(c, base):
        r = [res[(c, s)]["ate_m"] / res[(base, s)]["ate_m"] for s in seqs if (c, s) in res and (base, s) in res]
        return f"{100 * (np.exp(np.mean(np.log(r))) - 1):+.0f}%" if r else "-"
    lines = ["| config | " + " | ".join(short[s] for s in seqs) +
             f" | n | median | vs {BENCHMARK} | vs {BEST} | lost % | fps |",
             "|" + "---|" * (len(seqs) + 7)]
    for c in configs:
        done = [res[(c, s)] for s in seqs if (c, s) in res]
        cells = [f"{res[(c, s)]['ate_m']:.3f}" if (c, s) in res else "-" for s in seqs]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {len(done)} | {np.median([d['ate_m'] for d in done]):.3f}"
                     f" | {gm(c, BENCHMARK)} | {gm(c, BEST)} | {np.mean([d['lost_pct'] for d in done]):.1f}"
                     f" | {np.mean([d['fps'] for d in done]):.1f} |")
    (BENCH_DIR / "summary.md").write_text("# ATE RMSE (m) per sequence, all configurations\n\n"
                                          f"Benchmark: {BENCHMARK}. Best masked setup: {BEST} "
                                          "(the default of run_masked_dtvo.py).\n\n" + "\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--sequences", nargs="*", default=None, help="sequence folder names (default: all 12)")
    ap.add_argument("--redo", action="store_true", help="re-run finished tasks")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--tier", type=int, default=None, help="run tier N's fix variants on the champion")
    ap.add_argument("--combine", action="store_true", help="with --tier: run champion + best variant of each fix")
    args = ap.parse_args()
    _register_tiers()
    _register_extra()
    if args.tier is not None:
        args.configs = [*args.configs, *plan_tier(args.tier, args.combine)]
    if args.list:
        for k, v in CONFIGS.items():
            print(f"{k:24s} {v.note}  {v.set or ''}")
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
        (RUNS_DIR / c / "config.json").write_text(json.dumps(
            {"name": c, **asdict(CONFIGS[c]), "benchmark": BENCHMARK}, indent=1))
    tasks = [(c, s) for c in args.configs for s in seqs
             if args.redo or not (RUNS_DIR / c / s / "metrics.json").exists()
             or json.loads((RUNS_DIR / c / s / "metrics.json").read_text()).get("status") != "done"]
    # longest sequences first (balance), configurations interleaved
    tasks.sort(key=lambda t: -len(RGBDSequence(SEQ_DIRS[t[1]])))
    print(f"{len(tasks)} tasks, {args.jobs} jobs", flush=True)
    t0 = time.perf_counter()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.jobs, maxtasksperchild=1) as pool, \
            open(BENCH_DIR / "log.txt", "a") as log:
        for k, r in enumerate(pool.imap_unordered(run_task, tasks), 1):
            line = (f"[{k}/{len(tasks)}] {r['config']} {r['sequence']}: " + (
                f"ATE {r['ate_m']:.4f} m  RPE {r['rpe_m_per_s']:.4f} m/s  lost {r['lost_pct']:.1f}%  "
                f"{r['fps']:.1f} fps" if r["status"] == "done" else f"FAILED {r['error']}")
                    + f"  ({(time.perf_counter() - t0) / 60:.1f} min)")
            print(line, flush=True)
            log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
            log.flush()
    write_report()


if __name__ == "__main__":
    main()
