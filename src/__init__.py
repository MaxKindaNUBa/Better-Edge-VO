"""Better Edge VO: RGB-D edge-based visual odometry (DTVO) with the edges of moving objects removed.

    common/      dataset loading, preprocessing (box 1), edges (box 2), run folders, videos
    detection/   YOLO detector, class priors, depth cut-out, edge split, motion check, masking
    dtvo/        DTVO tracking + local mapping, multi-process front end, evaluation, C++ core
    run_dtvo.py, run_masked_dtvo.py, run_benchmark.py, build_detection_cache.py, demo.py
"""
