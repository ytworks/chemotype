"""GPU similarity kernel (CuPy): tiles of external scaffolds x reference scaffolds.

The device computes AND + popcount and the exact integer threshold test for a
whole tile, keeps per external scaffold only the best reference of each group
within the tile (maximum score, ties to the smallest reference rank), and
compacts what is left; only those hits travel back to the host, which merges
tiles.
A tile is 32,768 external x 64 reference scaffolds by default, i.e. a 4 MiB
uint16 result buffer; with fewer external scaffolds per block the tile takes
proportionally more references. On device out-of-memory the block size is halved and the
unfinished block retried; if the smallest block still does not fit, that block
is computed by the CPU kernel. Results must equal the CPU kernel exactly.

The driver is written against a small backend interface so that tiling,
pruning, retry and fallback are testable without a device.
"""

from __future__ import annotations

import numpy as np

from . import kernel_cpu
from .errors import ScafError
from .fpbits import FP_WORDS
from .threshold import Threshold

TILE_TARGETS = 32768
TILE_REFS = 64
MIN_TILE_TARGETS = 256

_KERNEL_SOURCE = r"""
extern "C" __global__
void tanimoto_tile(const unsigned long long* targets, const int* b,
                   const unsigned long long* refs, const int* a,
                   const int n_t, const int n_r, const long long p, const long long q,
                   unsigned short* out)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_t * n_r) return;
    const int i = (int)(idx / n_r);
    const int j = (int)(idx % n_r);
    int c = 0;
    for (int k = 0; k < 32; ++k)
        c += __popcll(targets[(long long)i * 32 + k] & refs[(long long)j * 32 + k]);
    /* accepted pairs store common bits + 1 so that 0 means "no hit" */
    out[idx] = ((p + q) * c >= p * ((long long)a[j] + b[i])) ? (unsigned short)(c + 1) : 0;
}

/* Keep a hit only if no other hit of the same target and the same group in this
   tile beats it: higher score c/(a+b-c), or equal score and smaller rank. */
extern "C" __global__
void group_max_filter(const unsigned short* out, const int* b, const int* a,
                      const int* group, const int* rank,
                      const int n_t, const int n_r, unsigned short* keep)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_t * n_r) return;
    const int i = (int)(idx / n_r);
    const int j = (int)(idx % n_r);
    const unsigned short v = out[idx];
    if (v == 0) { keep[idx] = 0; return; }
    const long long c = (long long)v - 1;
    const long long den = (long long)a[j] + b[i] - c;
    for (int k = 0; k < n_r; ++k) {
        if (k == j || group[k] != group[j]) continue;
        const unsigned short w = out[(long long)i * n_r + k];
        if (w == 0) continue;
        const long long c2 = (long long)w - 1;
        const long long den2 = (long long)a[k] + b[i] - c2;
        const long long left = c2 * den, right = c * den2;
        if (left > right || (left == right && rank[k] < rank[j])) { keep[idx] = 0; return; }
    }
    keep[idx] = v;
}
"""


class CupyBackend:
    """CUDA backend. Raises GPU_UNAVAILABLE at construction if it cannot run."""

    def __init__(self, device: int = 0):
        from . import gpuinfo  # noqa: F401  (fixes CUDA_DEVICE_ORDER before CUDA starts)
        try:
            import cupy
        except Exception as exc:
            raise ScafError(
                "GPU_UNAVAILABLE", f"CuPy is not importable: {exc}",
                hint="Use the GPU image (docker build --build-arg VARIANT=gpu) or "
                     "`pip install chemotype[gpu]`, or run with --engine cpu.") from exc
        try:
            count = cupy.cuda.runtime.getDeviceCount()
            if not 0 <= device < count:
                raise RuntimeError(f"device {device} requested, {count} visible")
            cupy.cuda.Device(device).use()       # every later allocation of this process goes here
            module = cupy.RawModule(code=_KERNEL_SOURCE)
            self._kernel = module.get_function("tanimoto_tile")
            self._filter = module.get_function("group_max_filter")
        except Exception as exc:
            raise ScafError(
                "GPU_UNAVAILABLE", f"no usable CUDA device: {exc}",
                hint="Check the driver and that the container was started with --gpus all, "
                     "or run with --engine cpu.") from exc
        self.cp = cupy
        self.device = device

    def upload(self, array: np.ndarray):
        return self.cp.asarray(array)

    def tile(self, targets, b, refs, a, p: int, q: int, group=None, rank=None):
        cp = self.cp
        n_t, n_r = int(targets.shape[0]), int(refs.shape[0])
        out = cp.zeros(n_t * n_r, dtype=cp.uint16)
        threads = 256
        blocks = (n_t * n_r + threads - 1) // threads
        self._kernel((blocks,), (threads,), (targets, b, refs, a, np.int32(n_t), np.int32(n_r),
                                             np.int64(p), np.int64(q), out))
        if group is not None:
            keep = cp.zeros(n_t * n_r, dtype=cp.uint16)
            self._filter((blocks,), (threads,), (out, b, a, group, rank, np.int32(n_t), np.int32(n_r), keep))
            out = keep
        hit = cp.flatnonzero(out)
        common = out[hit].astype(cp.int64) - 1
        hit = cp.asnumpy(hit).astype(np.int64)
        return hit // n_r, hit % n_r, cp.asnumpy(common)

    def is_oom(self, exc: BaseException) -> bool:
        return isinstance(exc, self.cp.cuda.memory.OutOfMemoryError)

    def release(self) -> None:
        self.cp.get_default_memory_pool().free_all_blocks()

    def pool_bytes(self) -> int:
        """Device memory currently held by this process's pool (grows to the peak in use)."""
        return int(self.cp.get_default_memory_pool().total_bytes())


_backend: CupyBackend | None = None


def use_device(device: int) -> CupyBackend:
    """Bind this process to one device. One process drives one device."""
    global _backend
    if _backend is None or _backend.device != device:
        _backend = CupyBackend(device)
    return _backend


def get_backend() -> CupyBackend:
    global _backend
    if _backend is None:
        _backend = CupyBackend(0)
    return _backend


def require_device() -> None:
    """Fail early with GPU_UNAVAILABLE instead of silently running on the CPU."""
    get_backend()


def similarity_hits(targets: np.ndarray, b: np.ndarray, refs: np.ndarray, a: np.ndarray, thr: Threshold,
                    stats: dict | None = None, backend=None, tile_targets: int = TILE_TARGETS,
                    tile_refs: int = TILE_REFS, min_tile_targets: int = MIN_TILE_TARGETS,
                    group: np.ndarray | None = None, rank: np.ndarray | None = None):
    """Same contract as :func:`kernel_cpu.similarity_hits` (targets ordered by ON count).

    With ``group`` and ``rank`` (one value per reference), the device drops every
    hit that another reference of the same group in the same tile beats, so the
    result is a subset that has the same maximum and the same tie-break winner
    per (group, target). Blocks that fall back to the CPU return all their pairs.
    """
    n, m = targets.shape[0], refs.shape[0]
    empty = np.zeros(0, dtype=np.int64)
    if n == 0 or m == 0:
        return empty, empty, empty
    backend = backend or get_backend()
    stats = stats if stats is not None else {}
    stats.setdefault("gpu_blocks_on_cpu", 0)
    b = np.asarray(b, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    block = max(min(tile_targets, n), 1)
    # A launch costs the same whether the tile is full or not, so when there are few
    # targets the reference side of the tile is widened to keep the same number of cells.
    refs_per_tile = min(m, max(tile_refs, (tile_targets * tile_refs) // block))
    # Per reference tile: the ON-count window any of its members can hit.
    ref_tiles = []
    for j0 in range(0, m, refs_per_tile):
        j1 = min(m, j0 + refs_per_tile)
        bounds = [thr.bounds(int(x)) for x in a[j0:j1]]
        ref_tiles.append((j0, j1, min(lo for lo, _ in bounds), max(hi for _, hi in bounds)))

    out_r, out_t, out_c = [], [], []

    def on_cpu(t0: int, t1: int) -> None:
        r, t, c = kernel_cpu.similarity_hits(np.ascontiguousarray(targets[t0:t1]), b[t0:t1], refs, a, thr)
        out_r.append(r)
        out_t.append(t + t0)
        out_c.append(c)
        stats["gpu_blocks_on_cpu"] += 1

    reduce_groups = group is not None
    if reduce_groups and rank is None:
        rank = np.arange(m)
    try:
        refs_dev = backend.upload(np.ascontiguousarray(refs).reshape(m, FP_WORDS))
        a_dev = backend.upload(a.astype(np.int32))
        group_dev = backend.upload(np.asarray(group).astype(np.int32)) if reduce_groups else None
        rank_dev = backend.upload(np.asarray(rank).astype(np.int32)) if reduce_groups else None
    except Exception as exc:
        if not backend.is_oom(exc):
            raise
        backend.release()
        on_cpu(0, n)
        return out_r[0], out_t[0], out_c[0]

    t0 = 0
    while t0 < n:
        t1 = min(n, t0 + block)
        try:
            part_r, part_t, part_c = [], [], []
            targets_dev = backend.upload(np.ascontiguousarray(targets[t0:t1]))
            b_dev = backend.upload(b[t0:t1].astype(np.int32))
            for j0, j1, lo, hi in ref_tiles:
                s = t0 + int(np.searchsorted(b[t0:t1], lo, "left"))
                e = t0 + int(np.searchsorted(b[t0:t1], hi, "right"))
                if e <= s:
                    continue
                if reduce_groups:
                    t, r, c = backend.tile(targets_dev[s - t0:e - t0], b_dev[s - t0:e - t0],
                                           refs_dev[j0:j1], a_dev[j0:j1], thr.p, thr.q,
                                           group_dev[j0:j1], rank_dev[j0:j1])
                else:
                    t, r, c = backend.tile(targets_dev[s - t0:e - t0], b_dev[s - t0:e - t0],
                                           refs_dev[j0:j1], a_dev[j0:j1], thr.p, thr.q)
                part_r.append(r + j0)
                part_t.append(t + s)
                part_c.append(c)
            del targets_dev, b_dev
        except Exception as exc:
            if not backend.is_oom(exc):
                raise
            targets_dev = b_dev = None
            backend.release()
            if block > min_tile_targets:
                block = max(min_tile_targets, block // 2)   # retry the unfinished block, smaller
                continue
            on_cpu(t0, t1)
            t0 = t1
            continue
        out_r += part_r
        out_t += part_t
        out_c += part_c
        t0 = t1

    if not out_r:
        return empty, empty, empty
    r, t, c = (np.concatenate(x).astype(np.int64) for x in (out_r, out_t, out_c))
    order = np.lexsort((t, r))   # the CPU kernel's order: by reference, then target
    return r[order], t[order], c[order]
