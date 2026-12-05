"""CPU baseline: packed uint64[32] AND + popcount with ON-count pruning."""

from __future__ import annotations

import numpy as np

from .threshold import Threshold

_EMPTY = np.zeros(0, dtype=np.int64)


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
