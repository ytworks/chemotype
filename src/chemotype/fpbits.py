"""Bit layout of the 2048-bit fingerprint.

Bit ``i`` lives in ``byte[i // 8]`` at position ``i % 8`` counted from the least
significant bit. Read as 32 little-endian uint64 words, bit ``i`` is bit
``i % 64`` of word ``i // 64``. One fingerprint is exactly 256 bytes.
"""

from __future__ import annotations

import numpy as np

FP_BITS = 2048
FP_BYTES = FP_BITS // 8
FP_WORDS = FP_BITS // 64
WORD_DTYPE = np.dtype("<u8")


def pack_onbits(onbits) -> bytes:
    """Pack an iterable of ON bit positions into the 256-byte layout."""
    buf = bytearray(FP_BYTES)
    for i in onbits:
        if not 0 <= i < FP_BITS:
            raise ValueError(f"bit {i} out of range")
        buf[i >> 3] |= 1 << (i & 7)
    return bytes(buf)


def pack_bitvector(bits01: np.ndarray) -> bytes:
    """Pack a length-2048 array of 0/1 values into the 256-byte layout."""
    if bits01.shape != (FP_BITS,):
        raise ValueError(f"expected {FP_BITS} bits, got shape {bits01.shape}")
    return np.packbits(bits01.astype(np.uint8, copy=False), bitorder="little").tobytes()


def onbits_from_bytes(fp: bytes) -> list[int]:
    """ON bit positions in ascending order (the inverse of :func:`pack_onbits`)."""
    arr = np.unpackbits(np.frombuffer(fp, dtype=np.uint8), bitorder="little")
    return np.flatnonzero(arr).tolist()


def popcount_bytes(fp: bytes) -> int:
    return int.from_bytes(fp, "little").bit_count()


def words_from_bytes(buf: bytes | bytearray | memoryview) -> np.ndarray:
    """View a buffer of concatenated fingerprints as ``uint64[n, 32]``."""
    arr = np.frombuffer(buf, dtype=WORD_DTYPE)
    return arr.reshape(-1, FP_WORDS)


def words_from_list(fps: list[bytes]) -> np.ndarray:
    if not fps:
        return np.zeros((0, FP_WORDS), dtype=WORD_DTYPE)
    return words_from_bytes(b"".join(fps)).copy()


def popcount_rows(words: np.ndarray) -> np.ndarray:
    """Number of ON bits of each row of ``uint64[n, 32]``."""
    if words.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    return np.bitwise_count(words).sum(axis=1, dtype=np.int64)
