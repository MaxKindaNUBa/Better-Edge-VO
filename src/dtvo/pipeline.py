"""Frame prefetching: the frame-only work of the next frames (loading, undistortion + pyramid,
edges, the edge filter's detection stage, per-frame depth / gradient maps) runs in a background
thread while the current frame is tracked and mapped.

    for inp in prefetched(vo, (seq[i] for i in range(len(seq))), masker):
        vo.process(inp, masker)

Same computations as vo.process(raw, masker), so the results are identical; only the order in
which the work happens changes. The background thread is the only one calling the edge
filter's detect(), so frames still reach the detector (and its tracker) in order.
"""
from __future__ import annotations

import queue
import threading
from typing import Iterable, Iterator

from ..common.dataset import RawFrame
from .system import DTVO, EdgeFilter, FrameInput

_DONE = object()


def _stage(src: Iterator, fn, depth: int, name: str) -> Iterator:
    """fn(item) for every item of src, computed up to `depth` items ahead in a background thread."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()
    error: list[BaseException] = []

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for item in src:
                if stop.is_set() or not put(fn(item)):
                    return
        except BaseException as e:  # noqa: BLE001 - handed to the consumer
            error.append(e)
        finally:
            put(_DONE)

    th = threading.Thread(target=work, name=name, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is _DONE:
                break
            yield item
    finally:
        stop.set()
        th.join(timeout=5)
    if error:
        raise error[0]


def prefetched(vo: DTVO, frames: Iterable[RawFrame], edge_filter: EdgeFilter | None = None,
               depth: int = 2) -> Iterator[FrameInput]:
    """vo.prepare_input(f, edge_filter) for every raw frame of `frames` (an iterable, e.g. a
    generator that loads them), computed up to `depth` frames ahead. Two background stages:
    frame preparation + edges, then the edge filter's detection (one thread, frames in order),
    so a slow detector (e.g. YOLO on the CPU) runs alongside the preparation of the next frame."""
    prepared = _stage(iter(frames), vo.prepare_frame_input, depth, "prefetch-prepare")
    if getattr(edge_filter, "detect", None) is None:
        yield from prepared
        return
    yield from _stage(prepared, lambda inp: vo.detect_input(inp, edge_filter), depth, "prefetch-detect")
