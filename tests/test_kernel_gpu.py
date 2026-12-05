"""GPU driver logic against the CPU kernel, with a NumPy stand-in for the device.

The real CuPy backend is exercised only where a CUDA device is present.
"""

import random

import numpy as np
import pytest

from chemotype import fpbits, kernel_cpu, kernel_gpu
from chemotype.errors import ScafError
from chemotype.threshold import Threshold


class FakeOOM(Exception):
    pass


class FakeBackend:
    """Implements the device contract in NumPy; refuses allocations above a budget."""

    def __init__(self, max_cells=None, max_upload_rows=None):
        self.max_cells, self.max_upload_rows = max_cells, max_upload_rows
        self.tiles, self.ooms, self.released = [], 0, 0

    def upload(self, array):
        if self.max_upload_rows is not None and array.ndim == 2 and array.shape[0] > self.max_upload_rows:
            self.ooms += 1
            raise FakeOOM()
        return array

    def tile(self, targets, b, refs, a, p, q, group=None, rank=None):
        n_t, n_r = targets.shape[0], refs.shape[0]
        if self.max_cells is not None and n_t * n_r > self.max_cells:
            self.ooms += 1
            raise FakeOOM()
        self.tiles.append((n_t, n_r))
        c = np.bitwise_count(targets[:, None, :] & refs[None, :, :]).sum(axis=2, dtype=np.int64)
        ok = (p + q) * c >= p * (a[None, :].astype(np.int64) + b[:, None].astype(np.int64))
        if group is not None:               # same rule as the device's group_max_filter
            den = a[None, :].astype(np.int64) + b[:, None].astype(np.int64) - c
            hit = ok.copy()                 # decisions read the unfiltered hits, like the device
            for i in range(n_t):
                js = np.flatnonzero(hit[i])
                for j in js:
                    for k in js:
                        if k == j or group[k] != group[j]:
                            continue
                        left, right = c[i, k] * den[i, j], c[i, j] * den[i, k]
                        if left > right or (left == right and rank[k] < rank[j]):
                            ok[i, j] = False
                            break
        t, r = np.nonzero(ok)
        return t, r, c[t, r]

    def is_oom(self, exc):
        return isinstance(exc, FakeOOM)

    def release(self):
        self.released += 1


@pytest.fixture(scope="module")
def data():
    rng = random.Random(9)
    refs = sorted((set(rng.sample(range(200), rng.randint(2, 60))) for _ in range(150)), key=len)
    tgts = [set(rng.sample(range(200), rng.randint(1, 70))) for _ in range(2400)]
    for _ in range(600):                 # near and exact copies of references
        near = set(rng.choice(refs))
        for _ in range(rng.randint(0, 3)):
            near.symmetric_difference_update({rng.randrange(200)})
        tgts.append(near or {0})
    tgts.sort(key=len)
    R = fpbits.words_from_list([fpbits.pack_onbits(s) for s in refs])
    T = fpbits.words_from_list([fpbits.pack_onbits(s) for s in tgts])
    return T, fpbits.popcount_rows(T), R, fpbits.popcount_rows(R)


def same(got, want):
    return all(np.array_equal(g, w) for g, w in zip(got, want))


@pytest.mark.parametrize("threshold", ["0.2", "0.5", "0.75", "1"])
def test_tiles_equal_cpu_kernel(data, threshold):
    T, b, R, a = data
    thr = Threshold.parse(threshold)
    want = kernel_cpu.similarity_hits(T, b, R, a, thr)
    assert len(want[0]) > 0
    backend = FakeBackend()
    got = kernel_gpu.similarity_hits(T, b, R, a, thr, backend=backend, tile_targets=512, tile_refs=64)
    assert same(got, want)
    assert all(n_t <= 512 and n_r <= 64 for n_t, n_r in backend.tiles)


def test_on_count_pruning_skips_tiles(data):
    T, b, R, a = data
    loose, tight = FakeBackend(), FakeBackend()
    kernel_gpu.similarity_hits(T, b, R, a, Threshold.parse("0.2"), backend=loose, tile_targets=512)
    kernel_gpu.similarity_hits(T, b, R, a, Threshold.parse("0.9"), backend=tight, tile_targets=512)
    cells = lambda be: sum(n_t * n_r for n_t, n_r in be.tiles)
    assert cells(tight) < cells(loose) / 2


def test_out_of_memory_halves_the_block_and_retries(data):
    T, b, R, a = data
    thr = Threshold.parse("0.5")
    want = kernel_cpu.similarity_hits(T, b, R, a, thr)
    backend = FakeBackend(max_cells=300 * 64)
    stats = {}
    got = kernel_gpu.similarity_hits(T, b, R, a, thr, stats=stats, backend=backend, tile_targets=2048,
                                     min_tile_targets=64)
    assert same(got, want)
    assert backend.ooms >= 2 and backend.released == backend.ooms
    assert max(n_t for n_t, _ in backend.tiles) <= 300
    assert stats["gpu_blocks_on_cpu"] == 0


def test_smallest_block_still_too_big_falls_back_to_cpu(data):
    T, b, R, a = data
    thr = Threshold.parse("0.5")
    want = kernel_cpu.similarity_hits(T, b, R, a, thr)
    stats = {}
    got = kernel_gpu.similarity_hits(T, b, R, a, thr, stats=stats, backend=FakeBackend(max_cells=10),
                                     tile_targets=1024, min_tile_targets=256)
    assert same(got, want)
    assert stats["gpu_blocks_on_cpu"] == -(-T.shape[0] // 256)

    stats = {}
    got = kernel_gpu.similarity_hits(T, b, R, a, thr, stats=stats, backend=FakeBackend(max_upload_rows=10))
    assert same(got, want) and stats["gpu_blocks_on_cpu"] == 1


def test_other_errors_are_not_swallowed(data):
    T, b, R, a = data

    class Broken(FakeBackend):
        def tile(self, *args):
            raise RuntimeError("driver fault")

    with pytest.raises(RuntimeError):
        kernel_gpu.similarity_hits(T, b, R, a, Threshold.parse("0.5"), backend=Broken())


def _device():
    try:
        return kernel_gpu.CupyBackend()
    except ScafError:
        return None


def test_missing_device_is_reported_not_hidden(monkeypatch):
    if _device() is not None:
        pytest.skip("a CUDA device is present")
    monkeypatch.setattr(kernel_gpu, "_backend", None)
    with pytest.raises(ScafError) as err:
        kernel_gpu.require_device()
    assert err.value.code == "GPU_UNAVAILABLE" and "--engine cpu" in err.value.hint


@pytest.mark.parametrize("threshold", ["0.2", "0.75", "1"])
def test_cupy_backend_equals_cpu_kernel(data, threshold):
    backend = _device()
    if backend is None:
        pytest.skip("no CUDA device / CuPy")
    T, b, R, a = data
    thr = Threshold.parse(threshold)
    got = kernel_gpu.similarity_hits(T, b, R, a, thr, backend=backend, tile_targets=1024)
    assert same(got, kernel_cpu.similarity_hits(T, b, R, a, thr))


def _winners(r, t, c, a, b, group, rank):
    """Reduce pairs to {(group, target): (num, den, rank)} with the judging rule."""
    g = group[r]
    keep = kernel_cpu.best_per_group(g, t, rank[r], c, a[r] + b[t] - c)
    return {(int(g[i]), int(t[i])): (int(c[i]), int(a[r[i]] + b[t[i]] - c[i]), int(rank[r[i]])) for i in keep}


@pytest.mark.parametrize("threshold", ["0.2", "0.5", "0.75"])
def test_device_side_group_maximum_keeps_the_winners(data, threshold):
    T, b, R, a = data
    rng = random.Random(4)
    group = np.array([rng.randrange(20) for _ in range(R.shape[0])])
    rank = np.array(rng.sample(range(1000), R.shape[0]))     # tie-break order unrelated to position
    thr = Threshold.parse(threshold)
    all_r, all_t, all_c = kernel_cpu.similarity_hits(T, b, R, a, thr)
    want = _winners(all_r, all_t, all_c, a, b, group, rank)
    r, t, c = kernel_gpu.similarity_hits(T, b, R, a, thr, backend=FakeBackend(), tile_targets=512,
                                         tile_refs=64, group=group, rank=rank)
    assert _winners(r, t, c, a, b, group, rank) == want
    assert len(r) <= len(all_r)
    if threshold == "0.2":
        assert len(r) < len(all_r)                             # the device really dropped pairs
    # Mixed: some blocks reduced on the device, others returned in full by the CPU fallback.
    stats = {}
    r, t, c = kernel_gpu.similarity_hits(T, b, R, a, thr, stats=stats, backend=FakeBackend(max_cells=200 * 64),
                                         tile_targets=256, min_tile_targets=256, group=group, rank=rank)
    assert _winners(r, t, c, a, b, group, rank) == want


@pytest.mark.parametrize("threshold", ["0.2", "0.5", "0.75"])
def test_cupy_group_maximum_on_device(data, threshold):
    backend = _device()
    if backend is None:
        pytest.skip("no CUDA device / CuPy")
    T, b, R, a = data
    rng = random.Random(4)
    group = np.array([rng.randrange(20) for _ in range(R.shape[0])])
    rank = np.array(rng.sample(range(1000), R.shape[0]))
    thr = Threshold.parse(threshold)
    want = _winners(*kernel_cpu.similarity_hits(T, b, R, a, thr), a, b, group, rank)
    r, t, c = kernel_gpu.similarity_hits(T, b, R, a, thr, backend=backend, tile_targets=512,
                                         group=group, rank=rank)
    assert _winners(r, t, c, a, b, group, rank) == want
    # The device filter and its NumPy stand-in keep exactly the same pairs.
    fake = kernel_gpu.similarity_hits(T, b, R, a, thr, backend=FakeBackend(), tile_targets=512,
                                      group=group, rank=rank)
    assert same((r, t, c), fake)


def test_cupy_out_of_memory_is_recognized_and_recovered(data):
    backend = _device()
    if backend is None:
        pytest.skip("no CUDA device / CuPy")
    T, b, R, a = data
    thr = Threshold.parse("0.5")
    want = kernel_cpu.similarity_hits(T, b, R, a, thr)
    pool = backend.cp.get_default_memory_pool()
    backend.release()
    seen = []
    real_is_oom = backend.is_oom
    backend.is_oom = lambda exc: (seen.append(type(exc).__name__), real_is_oom(exc))[1]
    pool.set_limit(size=1 << 20)             # 1 MiB: the 3000-row block and its tile do not fit
    try:
        stats = {}
        got = kernel_gpu.similarity_hits(T, b, R, a, thr, stats=stats, backend=backend,
                                         tile_targets=4096, min_tile_targets=64)
    finally:
        pool.set_limit(size=0)
        backend.is_oom = real_is_oom
        backend.release()
    assert same(got, want)
    assert seen and set(seen) == {"OutOfMemoryError"}     # the device really refused, and was recognized
    assert stats["gpu_blocks_on_cpu"] == 0                # smaller blocks fitted; no CPU fallback needed
