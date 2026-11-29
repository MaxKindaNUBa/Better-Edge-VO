"""One shared thread pool for per-frame image work (edge detection per pyramid level, distance
maps). OpenCV and large NumPy operations release the GIL, so these run in parallel; the work
and its arithmetic are the same as running it one by one.

Only submit leaf work (functions that do not themselves wait on this pool), so a full pool
can never deadlock.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

_POOL: ThreadPoolExecutor | None = None


def pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        n = int(os.environ.get("DTVO_IMG_THREADS", 0)) or min(8, os.cpu_count() or 1)
        _POOL = ThreadPoolExecutor(max_workers=n, thread_name_prefix="img")
    return _POOL
