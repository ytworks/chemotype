"""CPU baseline: packed uint64[32] AND + popcount with ON-count pruning.

Two implementations with one contract: a native kernel (``_ckernel.c``, loaded
with ctypes when it was built) and a NumPy kernel that is always available.
``SCAF_KERNEL=numpy`` forces the NumPy one; ``SCAF_KERNEL=native`` fails if the
native one is missing. They must return identical arrays.
"""

from __future__ import annotations

import ctypes
import importlib.machinery
import os
import sys
from pathlib import Path

import numpy as np

from .errors import ScafError
from .threshold import Threshold

_EMPTY = np.zeros(0, dtype=np.int64)
KERNEL_ENV = "SCAF_KERNEL"


def _find_native() -> Path | None:
    """The compiled kernel next to this package, or in an installed copy of it."""
    roots = [Path(__file__).parent]
    roots += [Path(entry) / "chemotype" for entry in sys.path if entry]
    for root in roots:
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            candidate = root / f"_ckernel{suffix}"
            if candidate.is_file():
                return candidate
    return None


def _load_native():
    path = _find_native()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
        if lib.scaf_kernel_abi() != 2:
            return None
    except (OSError, AttributeError):
        return None
    ptr = ctypes.c_void_p
    lib.scaf_similarity_hits.restype = ctypes.c_int64
    lib.scaf_similarity_hits.argtypes = [ptr, ptr, ctypes.c_int64, ptr, ptr, ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_int64, ptr, ptr, ptr, ptr, ptr, ctypes.c_int64]
    lib.scaf_block_targets.restype = ctypes.c_int64
    lib.scaf_common_bits.restype = None
    lib.scaf_common_bits.argtypes = [ptr, ctypes.c_int64, ptr, ptr]
    lib.scaf_kernel_variant.restype = ctypes.c_char_p
    lib.scaf_kernel_use.restype = ctypes.c_int
    lib.scaf_kernel_use.argtypes = [ctypes.c_char_p]
    return lib


_NATIVE = _load_native()


def active_kernel() -> str:
    """'native' or 'numpy': the implementation similarity_hits uses right now."""
    choice = os.environ.get(KERNEL_ENV, "").strip().lower()
    if choice in ("", "auto"):
        return "native" if _NATIVE is not None else "numpy"
    if choice == "numpy":
        return "numpy"
    if choice == "native":
        if _NATIVE is None:
            raise ScafError("CONFIG_INVALID", f"{KERNEL_ENV}=native, but the native kernel is not built",
                            hint="Install with a C compiler available (the Docker image has it), "
                                 f"or unset {KERNEL_ENV}.")
        return "native"
    raise ScafError("CONFIG_INVALID", f"{KERNEL_ENV} must be 'auto', 'native' or 'numpy', got {choice!r}")


def kernel_info() -> dict:
    """What `scaf doctor` and `scaf describe` report about the CPU kernel."""
    info = {"active": active_kernel(), "native_built": _NATIVE is not None}
    if _NATIVE is not None:
        info["native_variant"] = _NATIVE.scaf_kernel_variant().decode("ascii")
    return info


def _native_hits(targets, b, refs, a, thr: Threshold):
    n, m = targets.shape[0], refs.shape[0]
    targets = np.ascontiguousarray(targets, dtype=np.uint64)
    refs = np.ascontiguousarray(refs, dtype=np.uint64)
    b = np.ascontiguousarray(b, dtype=np.int64)
    a = np.ascontiguousarray(a, dtype=np.int64)
    scratch = np.empty(_NATIVE.scaf_block_targets(), dtype=np.int32)
    bounds = np.empty(2 * m, dtype=np.int64)
    capacity = max(4096, 2 * n)
    while True:
        out = [np.empty(capacity, dtype=np.int64) for _ in range(3)]
        found = _NATIVE.scaf_similarity_hits(
            targets.ctypes.data, b.ctypes.data, n, refs.ctypes.data, a.ctypes.data, m,
            thr.p, thr.q, scratch.ctypes.data, bounds.ctypes.data, out[0].ctypes.data,
            out[1].ctypes.data, out[2].ctypes.data, capacity)
        if found <= capacity:
            break
        capacity = found
    r, t, c = out[0][:found], out[1][:found], out[2][:found]
    order = np.lexsort((t, r))          # the kernel emits block by block; the contract is (ref, target)
    return r[order], t[order], c[order]


def similarity_hits(targets: np.ndarray, b: np.ndarray, refs: np.ndarray, a: np.ndarray,
                    thr: Threshold, tile_refs: int = 64, tile_cells: int = 1 << 16):
    """All (reference, target) pairs with Tanimoto >= thr.

    ``targets`` is ``uint64[n, 32]`` ordered by ascending ON count ``b``.
    References are taken in tiles of similar ON count; for a tile only the
    contiguous target range whose ON count can reach the threshold for any of
    its members is read, in blocks of about ``tile_cells`` pairs. The accept
    test itself is exact per pair. Returns ``(ref_idx, target_idx,
    common_bits)`` ordered by reference, then target.
    """
    n, m = targets.shape[0], refs.shape[0]
    if n == 0 or m == 0:
        return _EMPTY, _EMPTY, _EMPTY
    if active_kernel() == "native":
        return _native_hits(targets, b, refs, a, thr)
    return _numpy_hits(targets, b, refs, a, thr, tile_refs, tile_cells)


def _numpy_hits(targets, b, refs, a, thr: Threshold, tile_refs: int = 64, tile_cells: int = 1 << 16):
    n, m = targets.shape[0], refs.shape[0]
    b = np.asarray(b, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    weight = thr.p + thr.q
    lo = (thr.p * a + thr.q - 1) // thr.q
    hi = (thr.q * a) // thr.p
    by_count = np.argsort(a, kind="stable")
    out_r, out_t, out_c = [], [], []
    for j0 in range(0, m, tile_refs):
        idx = by_count[j0:j0 + tile_refs]
        tile = np.ascontiguousarray(refs[idx])
        tile_a = a[idx]
        start = int(np.searchsorted(b, lo[idx].min(), "left"))
        stop = int(np.searchsorted(b, hi[idx].max(), "right"))
        rows = max(1, tile_cells // len(idx))
        for s in range(start, stop, rows):
            e = min(stop, s + rows)
            c = np.bitwise_count(targets[s:e, None, :] & tile[None, :, :]).sum(axis=2, dtype=np.int64)
            ti, ri = np.nonzero(weight * c >= thr.p * (tile_a[None, :] + b[s:e, None]))
            if ti.size:
                out_r.append(idx[ri])
                out_t.append(ti + s)
                out_c.append(c[ti, ri])
    if not out_r:
        return _EMPTY, _EMPTY, _EMPTY
    r, t, c = np.concatenate(out_r), np.concatenate(out_t), np.concatenate(out_c)
    order = np.lexsort((t, r))
    return r[order], t[order], c[order]


def similarity_hits_unsorted(targets: np.ndarray, b: np.ndarray, refs: np.ndarray, a: np.ndarray,
                             thr: Threshold):
    """Same as :func:`similarity_hits` for targets in arbitrary order."""
    order = np.argsort(b, kind="stable")
    r, t, c = similarity_hits(np.ascontiguousarray(targets[order]), np.asarray(b)[order], refs, a, thr)
    return r, order[t], c


def best_per_group(group, target, ref, num, den):
    """Reduce pair hits to the maximum score per (group, target).

    Ties go to the smallest ``ref`` (references are numbered in key order).
    ``num/den`` with both below 2**12 maps to a distinct float64 for every
    distinct rational and to the same float64 for equal rationals, so ordering
    by the quotient is exact. Returns indices into the inputs, ordered by
    (group, target).
    """
    if len(group) == 0:
        return _EMPTY
    score = num.astype(np.float64) / den.astype(np.float64)
    order = np.lexsort((ref, -score, target, group))
    g, t = group[order], target[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (g[1:] != g[:-1]) | (t[1:] != t[:-1])
    return order[first]
