"""The bridge to cpp/routes.cpp: the paths of the others, many times faster than in Python.

Both functions return None if the library is not built, and then Python does it. ATC_NATIVE=0 turns it off.
"""

import ctypes
import os
from functools import lru_cache

import numpy as np

from ..native import FILE
from .windows import HORIZONS

THREADS = max(1, (os.cpu_count() or 2) // 2)


@lru_cache(1)
def _library():
    file = FILE.with_name(FILE.name.replace("flight", "routes"))
    if os.environ.get("ATC_NATIVE") == "0" or not file.exists():
        return None
    library = ctypes.CDLL(str(file))
    library.atc_book.restype = library.atc_memory.restype = None
    return library


def book(b, windows, mine, places):
    """`RouteBook.ahead`. `mine` has the flight number of each example, as an index of `b.number`, or -1."""
    library = _library()
    if library is None:
        return None
    own, others = (np.empty((len(windows), places, len(HORIZONS), 2), np.float32) for _ in range(2))
    kept = [_array(getattr(b, k), t) for k, t in _BOOK]
    asked = [_array(windows.now), _array(windows.altitude), _reach(windows), _array(mine, np.int32)]
    library.atc_book(*map(_pointer, kept), ctypes.c_int64(len(b.cells)), len(windows), *map(_pointer, asked), places, THREADS, _pointer(own), _pointer(others))
    return own, others


_BOOK = [(k, np.float32) for k in ("lat", "lon", "alt")] + [(k, np.int32) for k in ("leg", "date", "end", "number", "by_cell")] + [("cells", np.int64)]


def memory(m, windows, near, places):
    """`RouteMemory.ahead`. `near` has the list of positions around each example."""
    library = _library()
    if library is None or m.rows.shape[1] < 7:
        return None
    first = np.concatenate([[0], np.cumsum([len(p) for p in near])]).astype(np.int64)
    points = np.concatenate([np.asarray(p, np.int64) for p in near]) if first[-1] else np.zeros(1, np.int64)
    start = np.concatenate([[0], np.cumsum([len(t) for t in m.tracks])]).astype(np.int64)
    _, code = np.unique(np.concatenate([m.names.astype(str), np.asarray(windows.group).astype(str)]), return_inverse=True)
    code = code.astype(np.int32)
    out = np.empty((len(windows), places, len(HORIZONS), 2))
    a = [_array(m.rows[:, :7]), _array(np.concatenate(m.along)), _array(m.track_of, np.int32), start, _array(code[: len(m.names)])]
    b = [_array(windows.now), _array(windows.altitude), _reach(windows), _array(code[len(m.names) :]), first, points]
    limits = ctypes.c_double(m.angle), ctypes.c_double(m.height)
    library.atc_memory(*map(_pointer, a), len(windows), *map(_pointer, b), *limits, places, THREADS, _pointer(out))
    return out


def _reach(windows):
    return _array(windows.past[:, -1, 3][:, None] * np.array(HORIZONS, dtype=float))


def _array(values, kind=None):
    """Without a copy if it is already right. `kind` None keeps integers, and the rest is double."""
    values = np.asarray(values)
    return np.ascontiguousarray(values, kind or (values.dtype if values.dtype.kind == "i" else np.float64))


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)
