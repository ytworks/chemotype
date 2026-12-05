"""GPU similarity kernel (CuPy): tiles of external scaffolds x reference scaffolds.

Per block of external scaffolds (32,768 by default) the fingerprints are
uploaded once and stay on the device while every reference tile (64 references
by default; more when the block is small) is scored against them:

1. ``tanimoto_tile`` computes AND + popcount and the exact integer threshold
   test for the whole tile. One thread loads one external fingerprint into
   registers and scores a few references against it.
2. ``compact_hits`` keeps, per external scaffold, only the best reference of
   each group within the tile (maximum score, ties to the smallest rank) and
   appends the survivors to a hit buffer on the device.

Nothing is read back until the block is finished, so a block costs one
synchronization and one small transfer however many tiles it has. On device
out-of-memory the block size is halved and the unfinished block retried; if
the smallest block still does not fit, that block is computed by the CPU
kernel. Results must equal the CPU kernel exactly.

The driver is written against a small backend interface so that tiling,
pruning, retry and fallback are testable without a device.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import kernel_cpu
from .errors import ScafError
from .fpbits import FP_WORDS
from .threshold import Threshold

TILE_TARGETS = 32768
TILE_REFS = 64
MIN_TILE_TARGETS = 256
SINK_CAPACITY = 1 << 20      # hits a block can return before the buffer is grown and the block redone
_READ_THREADS = 8            # a single thread copies from the page cache at only ~2 GB/s
_READ_PART = 4 << 20

_KERNEL_SOURCE = r"""
#define REF_CHUNK 8

/* One thread: external fingerprint i against references [j0, j0 + REF_CHUNK). */
extern "C" __global__
void tanimoto_tile(const unsigned long long* targets, const int* b,
                   const unsigned long long* refs, const int* a,
                   const int n_t, const int n_r, const long long p, const long long q,
                   unsigned short* out)
{
    const int n_chunks = (n_r + REF_CHUNK - 1) / REF_CHUNK;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_t * n_chunks) return;
    const int i = (int)(idx / n_chunks);
    const int j0 = (int)(idx % n_chunks) * REF_CHUNK;
    const int j1 = (j0 + REF_CHUNK < n_r) ? j0 + REF_CHUNK : n_r;
    unsigned long long t[32];
    for (int k = 0; k < 32; ++k) t[k] = targets[(long long)i * 32 + k];
    const long long bi = b[i];
    for (int j = j0; j < j1; ++j) {
        const unsigned long long* r = refs + (long long)j * 32;
        int c = 0;
        for (int k = 0; k < 32; ++k) c += __popcll(t[k] & r[k]);
        /* accepted pairs store common bits + 1 so that 0 means "no hit" */
        out[(long long)i * n_r + j] =
            ((p + q) * c >= p * ((long long)a[j] + bi)) ? (unsigned short)(c + 1) : 0;
    }
}

/* Append the hits of a tile to the block's hit buffer. With use_groups, a hit is
   dropped when another hit of the same target and the same group in this tile
   beats it: higher score c/(a+b-c), or equal score and smaller rank. */
extern "C" __global__
void compact_hits(const unsigned short* out, const int* b, const int* a,
                  const int* group, const int* rank, const int use_groups,
                  const int n_t, const int n_r, const int t_off, const int j_off,
                  unsigned int* counter, const unsigned int capacity, int* hits)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_t * n_r) return;
    const unsigned short v = out[idx];
    if (v == 0) return;
    const int i = (int)(idx / n_r);
    const int j = (int)(idx % n_r);
    if (use_groups) {
        const long long c = (long long)v - 1;
        const long long den = (long long)a[j] + b[i] - c;
        for (int k = 0; k < n_r; ++k) {
            if (k == j || group[k] != group[j]) continue;
            const unsigned short w = out[(long long)i * n_r + k];
            if (w == 0) continue;
            const long long c2 = (long long)w - 1;
            const long long den2 = (long long)a[k] + b[i] - c2;
            const long long left = c2 * den, right = c * den2;
            if (left > right || (left == right && rank[k] < rank[j])) return;
        }
    }
    const unsigned int pos = atomicAdd(counter, 1u);
    if (pos < capacity) {           /* hits: int32[3][capacity] = target, reference, common bits */
        hits[pos] = i + t_off;
        hits[(size_t)capacity + pos] = j + j_off;
        hits[2 * (size_t)capacity + pos] = (int)v - 1;
    }
}
"""
_REF_CHUNK = 8
_THREADS = 256


class _Sink:
    """Hit buffer of one block, on the device. Filled by compact_hits, read once."""

    def __init__(self, cp, capacity: int):
        self.cp = cp
        self.counter = cp.zeros(1, dtype=cp.uint32)
        self._allocate(capacity)

    def _allocate(self, capacity: int) -> None:
        cp = self.cp
        self.capacity = int(capacity)
        self.hits = None
        self.hits = cp.empty((3, self.capacity), dtype=cp.int32)

    def reset(self) -> None:
        self.counter.fill(0)

    def collect(self):
        """(target, ref, common) of the block, or None if it overflowed (the buffer has
        then been grown to the needed size and the block must be recomputed)."""
        n = int(self.counter.get()[0])      # the one synchronization per block
        if n > self.capacity:
            self._allocate(n)
            return None
        if n == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty
        hits = self.hits[:, :n].get().astype(np.int64)
        return hits[0], hits[1], hits[2]


class CupyBackend:
    """CUDA backend bound to one device. Raises GPU_UNAVAILABLE if it cannot run."""

    def __init__(self, device: int = 0):
        from . import gpuinfo  # (importing it fixes CUDA_DEVICE_ORDER before CUDA starts)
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
            self._score = module.get_function("tanimoto_tile")
            self._compact = module.get_function("compact_hits")
        except Exception as exc:
            raise ScafError(
                "GPU_UNAVAILABLE", f"no usable CUDA device: {exc}",
                hint="Check the driver with nvidia-smi and that the container was started with "
                     "--gpus, or run with --engine cpu.") from exc
        self.cp = cupy
        self.device = device
        gpuinfo.mark_held(device, self.pool_bytes)
        self._out = None
        self._tile_sink = None
        self._pinned = None
        self._readers = None

    def upload(self, array: np.ndarray):
        return self.cp.asarray(array)

    def new_sink(self, capacity: int = SINK_CAPACITY) -> _Sink:
        return _Sink(self.cp, capacity)

    def tile_into(self, sink: _Sink, targets, b, refs, a, p: int, q: int, group=None, rank=None,
                  t_off: int = 0, j_off: int = 0) -> None:
        """Score one tile and append its hits to ``sink``. Does not wait for the device."""
        cp = self.cp
        n_t, n_r = int(targets.shape[0]), int(refs.shape[0])
        cells = n_t * n_r
        if self._out is None or self._out.size < cells:
            self._out = None
            self._out = cp.empty(cells, dtype=cp.uint16)     # every cell is written by tanimoto_tile
        threads = n_t * ((n_r + _REF_CHUNK - 1) // _REF_CHUNK)
        self._score(((threads + _THREADS - 1) // _THREADS,), (_THREADS,),
                    (targets, b, refs, a, np.int32(n_t), np.int32(n_r), np.int64(p), np.int64(q), self._out))
        use_groups = group is not None
        self._compact(((cells + _THREADS - 1) // _THREADS,), (_THREADS,),
                      (self._out, b, a, group if use_groups else a, rank if use_groups else a,
                       np.int32(1 if use_groups else 0), np.int32(n_t), np.int32(n_r),
                       np.int32(t_off), np.int32(j_off), sink.counter, np.uint32(sink.capacity),
                       sink.hits))

    def tile(self, targets, b, refs, a, p: int, q: int, group=None, rank=None):
        """One tile, waited for: (target, ref, common) in arbitrary order."""
        if self._tile_sink is None:
            self._tile_sink = self.new_sink()
        while True:
            self._tile_sink.reset()
            self.tile_into(self._tile_sink, targets, b, refs, a, p, q, group, rank)
            got = self._tile_sink.collect()
            if got is not None:
                return got

    def read_pinned(self, path, offset: int, nbytes: int) -> np.ndarray:
        """Read a file range into page-locked memory (fast to upload). The returned array
        is only valid until the next call."""
        if self._pinned is None or self._pinned[1] < nbytes:
            size = max(nbytes, 64 << 20)
            self._pinned = None
            self._pinned = (self.cp.cuda.alloc_pinned_memory(size), size)
        buf = np.frombuffer(self._pinned[0], dtype=np.uint8, count=nbytes)
        view = memoryview(buf)

        def read_part(start: int, stop: int) -> None:
            done = start
            while done < stop:                      # preadv releases the GIL
                got = os.preadv(fd, [view[done:stop]], offset + done)
                if not got:
                    raise ScafError("INDEX_CORRUPT", f"{path} is shorter than the index manifest says")
                done += got

        fd = os.open(path, os.O_RDONLY)
        try:
            step = max(_READ_PART, -(-nbytes // _READ_THREADS))
            parts = [(start, min(nbytes, start + step)) for start in range(0, nbytes, step)]
            if len(parts) <= 1:
                for start, stop in parts:
                    read_part(start, stop)
            else:
                if self._readers is None:
                    self._readers = ThreadPoolExecutor(_READ_THREADS)
                for future in [self._readers.submit(read_part, *part) for part in parts]:
                    future.result()
        finally:
            os.close(fd)
        return buf

    def is_oom(self, exc: BaseException) -> bool:
        return isinstance(exc, self.cp.cuda.memory.OutOfMemoryError)

    def release(self) -> None:
        self._out = None
        self.cp.get_default_memory_pool().free_all_blocks()

    def pool_bytes(self) -> int:
        """Device memory this process's pool holds on *this backend's* device.

        CuPy's default pool keeps one pool per device and answers for the current
        device, so the device is made current for the question; a process that has
        used two devices would otherwise report the other one's memory.
        """
        with self.cp.cuda.Device(self.device):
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

    buffered = hasattr(backend, "new_sink")     # hits stay on the device until the block ends
    sink = None
    t0 = 0
    while t0 < n:
        t1 = min(n, t0 + block)
        try:
            part_r, part_t, part_c = [], [], []
            targets_dev = backend.upload(np.ascontiguousarray(targets[t0:t1]))
            b_dev = backend.upload(b[t0:t1].astype(np.int32))
            windows = []
            for j0, j1, lo, hi in ref_tiles:
                s = t0 + int(np.searchsorted(b[t0:t1], lo, "left"))
                e = t0 + int(np.searchsorted(b[t0:t1], hi, "right"))
                if e > s:
                    windows.append((j0, j1, s, e))
            if buffered:
                if sink is None:
                    sink = backend.new_sink()
                while True:
                    sink.reset()
                    for j0, j1, s, e in windows:
                        backend.tile_into(sink, targets_dev[s - t0:e - t0], b_dev[s - t0:e - t0],
                                          refs_dev[j0:j1], a_dev[j0:j1], thr.p, thr.q,
                                          group_dev[j0:j1] if reduce_groups else None,
                                          rank_dev[j0:j1] if reduce_groups else None, s, j0)
                    got = sink.collect()
                    if got is not None:
                        break                    # otherwise the sink grew; recompute this block
                part_t.append(got[0])
                part_r.append(got[1])
                part_c.append(got[2])
            else:
                for j0, j1, s, e in windows:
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
            targets_dev = b_dev = sink = None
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
