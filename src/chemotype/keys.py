"""Scaffold key encoding and shard routing."""

from __future__ import annotations

import hashlib
import struct

N_SHARDS = 256


def encode_key(kind: str, key: bytes) -> bytes:
    """Length-prefixed UTF-8 encoding of (kind, canonical key)."""
    kind_b = kind.encode("utf-8")
    return struct.pack("<I", len(kind_b)) + kind_b + struct.pack("<I", len(key)) + key


def shard_of(kind: str, key: bytes) -> int:
    """Shard = first byte of SHA-256 of the encoded key.

    The hash only routes and partitions. Equality is always decided on the
    full key, so a hash collision can never merge two scaffolds.
    """
    return hashlib.sha256(encode_key(kind, key)).digest()[0]


def shard_name(shard: int) -> str:
    return f"{shard:02x}"
