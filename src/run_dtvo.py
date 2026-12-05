"""Plain DTVO (Yan, Li, Zhou 2022: every edge, the paper's settings) on TUM / Bonn sequences,
compared with ground truth. Same runner and options as src/run_masked_dtvo.py, without the
detector.

    python -m src.run_dtvo                                   -> dataset selector window
    python -m src.run_dtvo datasets/tum/rgbd_dataset_freiburg1_desk [more ...]
    options: --start N --frames N --no-mapping --no-weights --no-show --no-video --out-dir DIR

Output: results/<date>_<time>_run_dtvo/<sequence>/ dtvo_trajectory.txt, dtvo_metrics.json,
frames.csv, dtvo_plot.png, dtvo_video.mp4.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_masked_dtvo import main  # noqa: E402

if __name__ == "__main__":
    main(plain=True)
