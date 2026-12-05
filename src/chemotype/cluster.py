"""Deterministic Butina clustering of the unique reference scaffolds.

Per kind, scaffolds are ordered by canonical key (UTF-8 bytes) and every pair
with Tanimoto >= the cluster threshold is an edge. Repeatedly, the unassigned
scaffold with the most unassigned neighbours becomes a center and takes those
neighbours with it; neighbour counts are then recomputed ("reordering").
Ties between candidate centers go to the smallest key. Isolated scaffolds form
singleton groups. Group ids number all groups, across kinds, by center
(kind, key).
"""

from __future__ import annotations

import numpy as np

from .threshold import Threshold


def adjacency(words: np.ndarray, counts: np.ndarray, thr: Threshold) -> np.ndarray:
    """Boolean matrix of pairs with Tanimoto >= thr (diagonal cleared)."""
    n = words.shape[0]
    adj = np.zeros((n, n), dtype=bool)
    counts = counts.astype(np.int64)
    for i in range(n):
        c = np.bitwise_count(words & words[i]).sum(axis=1, dtype=np.int64)
        adj[i] = (thr.p + thr.q) * c >= thr.p * (counts + counts[i])
    np.fill_diagonal(adj, False)
    return adj


def butina(adj: np.ndarray) -> list[tuple[int, list[int]]]:
    """Clusters as (center, sorted members incl. center). Rows must be key-ordered."""
    n = adj.shape[0]
    unassigned = np.ones(n, dtype=bool)
    degree = adj.sum(axis=1, dtype=np.int64)
    clusters: list[tuple[int, list[int]]] = []
    remaining = n
    while remaining:
        masked = np.where(unassigned, degree, -1)
        center = int(np.argmax(masked))  # first maximum == smallest key among ties
        members = np.flatnonzero(adj[center] & unassigned)
        taken = np.concatenate(([center], members))
        unassigned[taken] = False
        degree -= adj[:, taken].sum(axis=1, dtype=np.int64)
        clusters.append((center, sorted(int(i) for i in taken)))
        remaining -= len(taken)
    return clusters


def cluster_references(kind_codes: np.ndarray, words: np.ndarray, counts: np.ndarray,
                       thr: Threshold) -> tuple[np.ndarray, np.ndarray]:
    """Assign every reference scaffold to a group.

    Inputs are the unique references in (kind, key) order. Returns
    ``(group_of_ref, center_ref_of_group)``; group numbers follow the centers'
    (kind, key) order, i.e. the order of their row index.
    """
    n = len(kind_codes)
    centers: list[int] = []
    membership: list[list[int]] = []
    for code in np.unique(kind_codes):
        rows = np.flatnonzero(kind_codes == code)
        for center, members in butina(adjacency(words[rows], counts[rows], thr)):
            centers.append(int(rows[center]))
            membership.append([int(rows[m]) for m in members])
    order = np.argsort(np.asarray(centers, dtype=np.int64), kind="stable")
    group_of_ref = np.full(n, -1, dtype=np.int64)
    center_of_group = np.zeros(len(order), dtype=np.int64)
    for gid, pos in enumerate(order):
        center_of_group[gid] = centers[pos]
        group_of_ref[membership[pos]] = gid
    assert (group_of_ref >= 0).all()
    return group_of_ref, center_of_group


def group_id_width(n_groups: int) -> int:
    return max(4, len(str(max(n_groups, 1))))


def format_group_id(index: int, width: int) -> str:
    """0-based group index -> 'G0001'. Fixed width keeps string order == numeric order."""
    return f"G{index + 1:0{width}d}"
