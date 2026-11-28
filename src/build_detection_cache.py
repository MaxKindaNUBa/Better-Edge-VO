"""Run the detector once over every sequence and cache the result (see src/detection/cache.py).

    conda run -n 312ml python -m src.build_detection_cache            -> all sequences under datasets/
    conda run -n 312ml python -m src.build_detection_cache SEQ_DIR ...
Writes results/bench/det_cache/<mode>/<sequence>.npz; existing caches are skipped.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.cache import build_cache  # noqa: E402

CACHE_DIR = ROOT / "results" / "bench" / "det_cache"


def all_sequences() -> list[Path]:
    return sorted(p.parent for p in (ROOT / "datasets").glob("*/*/rgb.txt"))


def cache_path(seq_dir: Path, mode: str = "coco") -> Path:
    return CACHE_DIR / mode / f"{Path(seq_dir).name}.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence", type=Path, nargs="*")
    ap.add_argument("--mode", default="coco")
    args = ap.parse_args()
    seqs = args.sequence or all_sequences()
    for k, s in enumerate(seqs, 1):
        out = cache_path(s, args.mode)
        if out.exists():
            print(f"[{k}/{len(seqs)}] {s.name}: cached already")
            continue
        t = time.perf_counter()
        n = build_cache(s, out, args.mode)
        print(f"[{k}/{len(seqs)}] {s.name}: {n} detections in {time.perf_counter() - t:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
