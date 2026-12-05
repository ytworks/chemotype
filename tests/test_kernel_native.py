"""The native CPU kernel must return exactly what the NumPy kernel returns."""

import random

import numpy as np
import pytest

from chemotype import fpbits, kernel_cpu
from chemotype.errors import ScafError
from chemotype.threshold import Threshold

needs_native = pytest.mark.skipif(kernel_cpu._NATIVE is None, reason="native kernel not built")
VARIANTS = ["generic", "popcnt", "avx2", "avx512vpopcntdq"]


@pytest.fixture(scope="module")
def data():
    rng = random.Random(21)
    refs = [set(rng.sample(range(300), rng.randint(1, 80))) for _ in range(130)]
    tgts = [set(rng.sample(range(300), rng.randint(1, 90))) for _ in range(2500)]
    for _ in range(700):
        near = set(rng.choice(refs))
        for _ in range(rng.randint(0, 3)):
            near.symmetric_difference_update({rng.randrange(300)})
        tgts.append(near or {0})
    # Bits in every word, including the last one.
    refs.append(set(range(0, 2048, 61)) | {2047})
    tgts.append(set(range(0, 2048, 61)) | {2047, 5})
    tgts.sort(key=len)
    R = fpbits.words_from_list([fpbits.pack_onbits(s) for s in refs])
    T = fpbits.words_from_list([fpbits.pack_onbits(s) for s in tgts])
    return T, fpbits.popcount_rows(T), R, fpbits.popcount_rows(R)


@needs_native
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("threshold", ["0.01", "0.2", "0.5", "0.75", "1"])
def test_native_equals_numpy(data, variant, threshold):
    T, b, R, a = data
    lib = kernel_cpu._NATIVE
    before = lib.scaf_kernel_variant()
    if not lib.scaf_kernel_use(variant.encode()):
        pytest.skip(f"this CPU has no {variant}")
    try:
        thr = Threshold.parse(threshold)
        got = kernel_cpu._native_hits(T, b, R, a, thr)
        want = kernel_cpu._numpy_hits(T, b, R, a, thr)
        assert len(want[0]) > 0
        if threshold == "0.01":
            assert len(want[0]) > 2 * T.shape[0]          # more hits than the first buffer: retry path
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and np.array_equal(g, w)
    finally:
        assert lib.scaf_kernel_use(before)


@needs_native
def test_native_accepts_non_contiguous_and_empty_inputs(data):
    T, b, R, a = data
    thr = Threshold.parse("0.5")
    got = kernel_cpu._native_hits(T[::2], b[::2], R[::3], a[::3], thr)
    want = kernel_cpu._numpy_hits(np.ascontiguousarray(T[::2]), b[::2], np.ascontiguousarray(R[::3]), a[::3], thr)
    assert all(np.array_equal(g, w) for g, w in zip(got, want))
    assert all(len(x) == 0 for x in kernel_cpu.similarity_hits(T[:0], b[:0], R, a, thr))
    assert all(len(x) == 0 for x in kernel_cpu.similarity_hits(T, b, R[:0], a[:0], thr))


def test_kernel_selection_by_environment(data, monkeypatch):
    T, b, R, a = data
    thr = Threshold.parse("0.5")
    monkeypatch.setenv(kernel_cpu.KERNEL_ENV, "numpy")
    assert kernel_cpu.active_kernel() == "numpy"
    numpy_result = kernel_cpu.similarity_hits(T, b, R, a, thr)
    monkeypatch.setenv(kernel_cpu.KERNEL_ENV, "bogus")
    with pytest.raises(ScafError):
        kernel_cpu.active_kernel()
    monkeypatch.setenv(kernel_cpu.KERNEL_ENV, "native")
    if kernel_cpu._NATIVE is None:
        with pytest.raises(ScafError):
            kernel_cpu.active_kernel()
    else:
        native_result = kernel_cpu.similarity_hits(T, b, R, a, thr)
        assert all(np.array_equal(g, w) for g, w in zip(native_result, numpy_result))
    monkeypatch.delenv(kernel_cpu.KERNEL_ENV)
    assert kernel_cpu.kernel_info()["active"] in ("native", "numpy")
