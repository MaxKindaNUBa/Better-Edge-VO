"""Frame front end in separate processes: the frame-only work of pipeline.prefetched (loading,
undistortion + pyramid, edges, per-frame maps; the edge filter's detection stage: YOLO, cut-outs,
edge split) runs in two worker processes, so it never competes with tracking and mapping for the
main process's GIL.

    source (frames) --> [prepare process] --frame, edges, maps--------------------> main process
                               |                                                   (track + map)
                               +--rgb, depth, level-0 edges--> [detect process] --pre-->

Same computations as pipeline.prefetched, so the results are identical. Frames travel through
rings of shared-memory slots (pickle protocol 5: arrays are copied once into the slot and once
out of it, no pickling of their bytes); a slot is reused only after the receiver has copied it.

    with ProcessFrontend(vo, SequenceSource(seq_dir, 0, n), masker,
                         detector=functools.partial(Detector, "coco_fast_int8", cfg)) as fe:
        for inp in fe:
            vo.process(inp, masker)

The masker in the main process does not need a detector (it is given each frame's `pre`); the
detector is built inside the detect process by the picklable factory `detector`.
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import queue
import time
import traceback
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from ..common.dataset import Camera, RGBDSequence
from ..common.preprocess import PreparedFrame
from .system import DTVO, DTVOConfig, FrameInput, frame_maps_needed, prepare_frame_input

_ALIGN = 64


def _cpus(spec: str | None) -> set[int] | None:
    """'0-7,12' -> {0..7, 12}; None / '' -> None."""
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def auto_cpus() -> dict:
    """CPU sets for a hybrid CPU (fast + slow cores, e.g. Intel P / E cores), from each CPU's
    maximum frequency: the detector gets the last third of the fast CPUs (YOLO is several times
    slower on slow cores), the main process the other fast CPUs + 2 slow ones, the prepare
    workers the remaining slow ones. {} (no pinning) if all cores are alike or unknown.
    Measured on an i7-13650HX (P: 0-11, E: 12-19) -> main 0-7,12-13, detect 8-11, prepare 14-19:
    walking_xyz 24 -> 30 fps live."""
    import os
    try:
        cpus = sorted(os.sched_getaffinity(0))
        freq = {c: int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq").read_text()) for c in cpus}
    except (OSError, ValueError, AttributeError):
        return {}
    top = max(freq.values())
    fast = [c for c in cpus if freq[c] >= 0.9 * top]
    slow = [c for c in cpus if freq[c] < 0.9 * top]
    if len(slow) < 4 or len(fast) < 6:
        return {}
    det = fast[-max(2, len(fast) // 3):]
    as_spec = lambda cs: ",".join(map(str, cs))  # noqa: E731
    return {"main": as_spec(fast[:-len(det)] + slow[:2]), "detect": as_spec(det), "prepare": as_spec(slow[2:])}


def pin(spec: str | None):
    """Restrict this process's calling thread (and the threads it starts later) to the CPUs in
    spec ('0-7,12'); no-op for None. Linux only (os.sched_setaffinity)."""
    import os
    cpus = _cpus(spec)
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)


@dataclass
class SequenceSource:
    """Frames start..stop-1 of a TUM / Bonn sequence, loaded inside the prepare process."""
    seq_dir: str | Path
    start: int = 0
    stop: int | None = None
    step: int = 1

    def __iter__(self):
        seq = RGBDSequence(self.seq_dir)
        stop = len(seq) if self.stop is None else min(self.stop, len(seq))
        for i in range(self.start, stop, self.step):
            yield seq[i]

    def shard(self, k: int, n: int) -> "SequenceSource":
        """Every n-th frame starting at the k-th (worker k of n)."""
        return SequenceSource(self.seq_dir, self.start + k * self.step, self.stop, self.step * n)


class _Error:
    def __init__(self, where: str):
        self.text = f"{where}:\n{traceback.format_exc()}"


class _Channel:
    """One-way, in-order object channel between processes; the arrays inside each object travel
    through a ring of shared-memory slots, the rest (small) through a queue."""

    def __init__(self, ctx, n_slots: int, slot_bytes: int):
        self.n_slots, self.slot_bytes = n_slots, slot_bytes
        self._shm = shared_memory.SharedMemory(create=True, size=n_slots * slot_bytes)
        self.name = self._shm.name
        self._data, self._free = ctx.Queue(), ctx.Queue()
        for s in range(n_slots):
            self._free.put(s)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_shm"] = None
        return d

    def _buf(self):
        if self._shm is None:
            self._shm = shared_memory.SharedMemory(name=self.name)
        return self._shm.buf

    def send(self, obj):
        bufs: list[pickle.PickleBuffer] = []
        head = pickle.dumps(obj, protocol=5, buffer_callback=bufs.append)
        raws = [b.raw() for b in bufs]
        total = sum(-(-r.nbytes // _ALIGN) * _ALIGN for r in raws)
        if not raws or total > self.slot_bytes:   # no arrays / too big for a slot: through the queue
            self._data.put((None, pickle.dumps(obj, protocol=5), None, 0))
            return
        slot = self._free.get()
        buf, base = self._buf(), slot * self.slot_bytes
        off, layout = 0, []
        for r in raws:
            n = r.nbytes
            buf[base + off:base + off + n] = r
            layout.append((off, n))
            off += -(-n // _ALIGN) * _ALIGN
        self._data.put((slot, head, layout, off))

    def recv(self, alive: Callable[[], bool]):
        while True:
            try:
                slot, head, layout, used = self._data.get(timeout=0.5)
                break
            except queue.Empty:
                if not alive():
                    raise RuntimeError("a front-end process died") from None
        if slot is None:
            return pickle.loads(head)
        arena = np.empty(used, np.uint8)
        arena[:] = np.frombuffer(self._buf(), np.uint8, used, slot * self.slot_bytes)
        self._free.put(slot)
        return pickle.loads(head, buffers=[arena[o:o + n] for o, n in layout])

    def close(self, unlink: bool):
        if self._shm is not None:
            self._shm.close()
            if unlink:
                self._shm.unlink()
            self._shm = None


def _prepare_proc(camera: Camera, cfg: DTVOConfig, source, keep_raw: bool, go, to_main: _Channel,
                  to_det: _Channel | None, cpus: str | None = None):
    pin(cpus)
    from .tracking import cache_edge_orientation, image_gradient, vertex_normal_maps
    from ..common.edges import depth_discontinuities
    try:
        need_vn, need_g = frame_maps_needed(cfg.track)
        go.wait()
        for raw in source:
            inp = prepare_frame_input(raw, camera, cfg)
            f = inp.frame
            maps = [(vertex_normal_maps(l) if need_vn else None, image_gradient(l.gray) if need_g else None,
                     cache_edge_orientation(l.gray, e) if need_g else None)
                    for l, e in zip(f.levels, inp.edges)]
            if to_det is not None:
                full = f.full
                disc = depth_discontinuities(full.depth, full.valid, cfg.edges, 0)   # cached by the edges
                to_det.send((PreparedFrame(f.timestamp, f.rgb, [full]), inp.edges[0], disc))
            if not keep_raw:
                inp.raw = None
            to_main.send((inp, maps))
    except BaseException:  # noqa: BLE001 - handed to the main process
        to_main.send(_Error("prepare process"))
    finally:
        to_main.send(None)
        if to_det is not None:
            to_det.send(None)


def _detect_proc(detector_factory, spec: dict, camera: Camera, warmup: int, ready, from_prep: list[_Channel],
                 to_main: _Channel, cpus: str | None = None):
    pin(cpus)
    from ..common.edges import prime_depth_discontinuities
    from ..detection.masking import detect_stage
    try:
        det = detector_factory()
        # this process runs no Canny (edges come from the prepare workers; see common/edges.py), so
        # one OpenCV thread: OpenCV's pool would only compete with the detector's for the CPUs
        import cv2
        cv2.setNumThreads(1)
        if warmup > 0:   # model load / first inference, then a fresh tracker
            img = np.zeros((camera.height, camera.width, 3), np.uint8)
            for _ in range(warmup):
                det(img)
            if getattr(det, "tracker", None) is not None:
                det.tracker = type(det.tracker)()
        ready.set()
        i = 0
        while True:
            msg = from_prep[i % len(from_prep)].recv(lambda: True)   # frames in order
            i += 1
            if msg is None:
                break
            frame, e0, disc = msg
            prime_depth_discontinuities(frame.full.depth, frame.full.valid, spec["ecfg"], 0, disc)
            t0 = time.perf_counter()
            pre = detect_stage(det, frame, e0, **spec)
            to_main.send((pre, time.perf_counter() - t0))
    except BaseException:  # noqa: BLE001
        ready.set()
        to_main.send(_Error("detect process"))
    finally:
        to_main.send(None)


class _NoMainImport:
    """While starting the workers: keep spawn from re-running the caller's __main__ script (the
    workers only need src modules), so scripts need no `if __name__ == "__main__"` guard."""

    def __enter__(self):
        import sys
        self.m = sys.modules["__main__"]
        self.saved = {k: getattr(self.m, k) for k in ("__file__", "__spec__") if hasattr(self.m, k)}
        for k in self.saved:
            delattr(self.m, k)
        self.m.__spec__ = None

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(self.m, k, v)


class ProcessFrontend:
    """Iterate FrameInputs (as pipeline.prefetched yields them) computed by worker processes.

    vo: gives the camera and config. source: picklable iterable of raw frames (SequenceSource;
    with prepare_workers > 1 it must have shard(k, n)). edge_filter: a MovingObjectMask (its
    detect settings are used) or None. detector: picklable factory of the detector, built in the
    detect process. prepare_workers: processes preparing frames (worker k takes frames k, k + n,
    ...). slots: frames in flight per channel. cpus: CPU sets per process, e.g. {"main": "0-7",
    "prepare": "12-19", "detect": "8-11"}; default auto_cpus() (hybrid CPUs only), overridden by
    env DTVO_CPUS_MAIN / _PREPARE / _DETECT, DTVO_CPUS=off for none. "main" pins the calling
    thread and the threads it starts from then on (the C++ pools start on first use)."""

    def __init__(self, vo: DTVO, source, edge_filter=None, detector: Callable | None = None,
                 prepare_workers: int = 2, slots: int = 3, warmup: int = 3, keep_raw: bool = False,
                 frame_bytes: int = 32 << 20, cpus: dict | None = None):
        import os
        self.receive_ahead = 2
        self._main_cpus = None
        if cpus is None:   # env DTVO_CPUS=off: no pinning; DTVO_CPUS_<PROC>: that process's set
            cpus = {} if os.environ.get("DTVO_CPUS") == "off" else auto_cpus()
            for k in ("main", "prepare", "detect"):
                cpus[k] = os.environ.get(f"DTVO_CPUS_{k.upper()}", cpus.get(k))
        self.cpus = cpus
        spec = edge_filter.detect_spec() if edge_filter is not None and detector is not None else None
        if not hasattr(source, "shard"):
            prepare_workers = 1
        ctx = mp.get_context("spawn")
        self._go, ready = ctx.Event(), ctx.Event()
        self._chans: list[_Channel] = []
        self._main_ch, to_det, self._procs = [], [], []
        for k in range(prepare_workers):
            self._main_ch.append(_Channel(ctx, slots, frame_bytes))
            to_det.append(_Channel(ctx, slots, frame_bytes // 4) if spec is not None else None)
        self._pre_ch = _Channel(ctx, slots, frame_bytes // 2) if spec is not None else None
        self._chans = self._main_ch + [c for c in to_det if c is not None] + [c for c in [self._pre_ch] if c]
        self._prep = []
        for k in range(prepare_workers):
            src = source.shard(k, prepare_workers) if prepare_workers > 1 else source
            p = ctx.Process(target=_prepare_proc, name=f"frontend-prepare-{k}", daemon=True,
                            args=(vo.camera, vo.cfg, src, keep_raw, self._go, self._main_ch[k], to_det[k],
                                  cpus.get("prepare")))
            with _NoMainImport():
                p.start()
            self._prep.append(p)
        self._det = None
        if spec is not None:
            self._det = ctx.Process(target=_detect_proc, name="frontend-detect", daemon=True,
                                    args=(detector, spec, vo.camera, warmup, ready, to_det, self._pre_ch, cpus.get("detect")))
            with _NoMainImport():
                self._det.start()
            while not ready.wait(0.5):
                if not self._det.is_alive():
                    raise RuntimeError("detect process died during start-up")
        self._main_cpus = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        pin(cpus.get("main"))

    def _receive(self) -> Iterator[FrameInput]:
        from .tracking import cache_edge_orientation, prime_frame_maps
        self._go.set()
        i = 0
        while True:
            k = i % len(self._main_ch)
            msg = self._main_ch[k].recv(self._prep[k].is_alive)
            if isinstance(msg, _Error):
                raise RuntimeError(msg.text)
            if msg is None:
                break
            i += 1
            inp, maps = msg
            for lvl, em, (vn, g, th) in zip(inp.frame.levels, inp.edges, maps):
                prime_frame_maps(lvl, vn, g)
                if th is not None:
                    cache_edge_orientation(lvl.gray, em, th)
            if self._pre_ch is not None:
                got = self._pre_ch.recv(self._det.is_alive)
                if isinstance(got, _Error):
                    raise RuntimeError(got.text)
                if got is None:
                    raise RuntimeError("detect process ended early")
                inp.pre, inp.t_detect = got
            yield inp

    def __iter__(self) -> Iterator[FrameInput]:
        """Frames in order. A receiver thread copies the next frames out of shared memory while
        the current one is processed (numpy copies release the GIL)."""
        from .pipeline import _stage
        yield from _stage(self._receive(), lambda x: x, self.receive_ahead, "frontend-receive")

    def close(self):
        for p in self._prep + [self._det]:
            if p is not None and p.is_alive():
                p.terminate()
                p.join(2)
        for c in self._chans:
            c.close(unlink=True)
        if self._main_cpus is not None:   # the calling thread may use every CPU again
            import os
            os.sched_setaffinity(0, self._main_cpus)
            self._main_cpus = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
