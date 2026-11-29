"""Per-frame memo for pure image functions that several pipeline stages call on the same arrays
(image gradients, depth discontinuities, vertex / normal maps). Results are keyed by the
*identity* of the input array (plus any extra key), not its contents: one frame's arrays are
computed once however many stages ask. The cache holds a reference to each key array, so its
id cannot be reused by a new array while the entry is alive; it keeps only the last few frames.
Thread safe (the frame prefetcher may fill it while the tracker reads it).

Cached results are shared: callers must treat them as read-only.
"""
from __future__ import annotations

import threading
from typing import Callable, Hashable


class IdentityMemo:
    def __init__(self, size: int = 12):
        self.size = size
        self._items: list[tuple[object, Hashable, object]] = []
        self._lock = threading.Lock()

    def get(self, key_obj: object, extra: Hashable, compute: Callable[[], object]):
        with self._lock:
            for k, e, v in self._items:
                if k is key_obj and e == extra:
                    return v
        v = compute()
        with self._lock:
            self._items.append((key_obj, extra, v))
            if len(self._items) > self.size:
                self._items.pop(0)
        return v

    def peek(self, key_obj: object, extra: Hashable, default=None):
        """The cached value, or default (nothing is computed)."""
        with self._lock:
            for k, e, v in self._items:
                if k is key_obj and e == extra:
                    return v
        return default
