# Better Edge VO

RGB-D edge-based visual odometry that stays accurate when moving objects are in view.
Built on a reimplementation of DTVO (Yan et al. 2022, *Robust and efficient edge-based
visual odometry*): YOLO11-seg detections, cut out with depth and confirmed by a depth motion
check, have their edges removed before tracking. Runs at ~30 fps on a laptop CPU (C++ core,
INT8 detector, multi-process front end). Course project for AM5011 Virtual Reality Engineering.

## Layout

```
src/
  common/        dataset loading, preprocessing, edges, Tk dataset picker, run folders, video
  detection/     YOLO11-seg detector, class priors, depth cut-out, edge split, motion check, masking
  dtvo/          DTVO tracking + local mapping, multi-process front end, evaluation, visualisation
  cpp/           C++ core (tracking, window optimisation, DT maps, preprocessing, masks)
  tests/         pytest suite
  run_dtvo.py              plain DTVO (the paper's method)
  run_masked_dtvo.py       masked DTVO vs plain DTVO: trajectories, metrics, plot, video
  run_benchmark.py         12-sequence benchmark with cached detections
  build_detection_cache.py run YOLO once per sequence for the benchmark
  demo.py                  presentation videos (edges / moving-object edges)
scripts/
  download_datasets.sh     TUM RGB-D + Bonn RGB-D Dynamic sequences -> datasets/
  build_cpp.sh             build the C++ core -> src/dtvo/_core*.so
  quantize_yolo.py         INT8 CPU detector (OpenVINO + NNCF)
  live_bench.py            live CPU speed and per-stage latency
```

Not tracked (see `.gitignore`): `datasets/`, `models/`, `results/`, `output_videos/`, `papers/`.

## Setup

```bash
pip install -r requirements-lock.txt       # exact versions (requirements.txt: minimum versions)
bash scripts/download_datasets.sh          # ~27 GB into datasets/tum and datasets/bonn
bash scripts/build_cpp.sh                  # optional: without it everything runs in Python
```

YOLO weights are downloaded into `models/` by Ultralytics on first use. For the INT8 CPU
detector run one `--mode coco_fast` sequence, then `python scripts/quantize_yolo.py`.

## Usage (from the project root)

```bash
python -m src.run_dtvo datasets/tum/rgbd_dataset_freiburg1_desk
python -m src.run_masked_dtvo datasets/bonn/rgbd_bonn_crowd            # no path: selector window
python -m src.run_masked_dtvo datasets/bonn/rgbd_bonn_crowd --mode coco_fast_int8 --mp   # live, CPU
python -m src.run_benchmark --list
python -m src.demo moving datasets/tum/rgbd_dataset_freiburg3_walking_xyz
python -m pytest src/tests -p no:cacheprovider
```

Each run writes to `results/<date>_<time>_<script>/` (run_info.json, log.txt, per-sequence
trajectories, metrics, plot and video). Run any script with `--help` for its options.
