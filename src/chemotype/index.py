"""Read access to a published index snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import chem, fpbits, keys, manifest
from .errors import ScafError
from .index_build import DICT_FILE, POP_SLOTS, SHARD_FILES, chunk_name


def _corrupt(path, why: str) -> ScafError:
    return ScafError("INDEX_CORRUPT", f"{path}: {why}",
                     hint="Run `scaf verify` on the index; rebuild it with `scaf build --force` if it fails.")


@dataclass
class Shard:
    shard: int
    path: Path
    n_keys: int
    words: np.ndarray      # uint64[n_keys, 32], ordered by (kind, on_bits, key)
    fp_lid: np.ndarray     # uint32[n_keys], local_id of each fingerprint row
    popstart: np.ndarray   # uint64[2, 2050]
    members: np.ndarray    # row ids
    offsets: np.ndarray    # uint64[n_keys + 1]
    _dictionary: pa.Table | None = None

    def kind_range(self, code: int) -> tuple[int, int]:
        return int(self.popstart[code, 0]), int(self.popstart[code, POP_SLOTS - 1])

    def on_bits(self, code: int) -> np.ndarray:
        """ON-bit count of every fingerprint row of one kind."""
        lo, hi = self.kind_range(code)
        return np.repeat(np.arange(POP_SLOTS - 1), np.diff(self.popstart[code].astype(np.int64)))[:hi - lo]

    def dictionary(self) -> pa.Table:
        """The key dictionary, memory-mapped: only the rows that are read get touched."""
        if self._dictionary is None:
            path = self.path / DICT_FILE
            try:
                table = pa.ipc.open_file(pa.memory_map(str(path), "r")).read_all()
            except Exception as exc:
                raise _corrupt(path, f"unreadable: {exc}") from exc
            if table.num_rows != self.n_keys:
                raise _corrupt(path, f"has {table.num_rows} rows, expected {self.n_keys}")
            self._dictionary = table.combine_chunks()
        return self._dictionary

    @property
    def n_acyclic(self) -> int:
        return int(self.popstart[0, -1] - self.popstart[0, 0])

    def find_keys(self, kind: str, key_list: list[str]) -> list[int | None]:
        """local_id of each (kind, key), by binary search in the sorted dictionary.

        Equality is decided on the full key, never on a hash or a fingerprint.
        """
        column = self.dictionary().column("key").chunk(0)
        first, last = (0, self.n_acyclic) if kind == chem.KIND_ACYCLIC else (self.n_acyclic, self.n_keys)
        out: list[int | None] = []
        for key in key_list:
            want = key.encode("utf-8")
            lo, hi = first, last
            while lo < hi:
                mid = (lo + hi) // 2
                if column[mid].as_py().encode("utf-8") < want:
                    lo = mid + 1
                else:
                    hi = mid
            out.append(lo if lo < last and column[lo].as_py() == key else None)
        return out

    def members_of(self, local_id: int) -> np.ndarray:
        return self.members[int(self.offsets[local_id]):int(self.offsets[local_id + 1])]


class Index:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = manifest.load_manifest(self.path, "index")
        self.row_dtype = np.dtype("<u4" if self.manifest["row_id_dtype"] == "uint32" else "<u8")
        self.shard_ids = sorted(int(name, 16) for name in self.manifest["shards"])
        chunks = self.manifest["chunks"]
        self._chunk_starts = np.array([c["row_start"] for c in chunks], dtype=np.int64)
        self._chunk_ids = [c["chunk_id"] for c in chunks]

    @property
    def digest(self) -> str:
        return self.manifest["digest"]

    def open_shard(self, shard: int) -> Shard:
        name = keys.shard_name(shard)
        entry = self.manifest["shards"].get(name)
        if entry is None:
            raise _corrupt(self.path, f"shard {name} is not part of the index")
        sdir = self.path / "shards" / name
        n = entry["n_keys"]
        for fname in SHARD_FILES:
            if not (sdir / fname).is_file():
                raise _corrupt(sdir / fname, "missing")

        def load(fname: str, dtype, count: int):
            path = sdir / fname
            expected = count * np.dtype(dtype).itemsize
            if path.stat().st_size != expected:
                raise _corrupt(path, f"is {path.stat().st_size} bytes, expected {expected}")
            if count == 0:
                return np.zeros(0, dtype=dtype)
            return np.memmap(path, dtype=dtype, mode="r")

        words = load("fp.bin", fpbits.WORD_DTYPE, n * fpbits.FP_WORDS).reshape(-1, fpbits.FP_WORDS)
        popstart = np.array(load("popstart.bin", "<u8", len(chem.KINDS) * POP_SLOTS)).reshape(
            len(chem.KINDS), POP_SLOTS)
        offsets = load("offsets.bin", "<u8", n + 1)
        if int(popstart[-1, -1]) != n or int(offsets[0]) != 0 or int(offsets[-1]) != entry["n_rows"]:
            raise _corrupt(sdir, "popstart/offsets disagree with the manifest counts")
        return Shard(shard=shard, path=sdir, n_keys=n, words=words,
                     fp_lid=load("fp_lid.bin", "<u4", n), popstart=popstart,
                     members=load("members.bin", self.row_dtype, entry["n_rows"]), offsets=offsets)

    def catalog_rows(self, row_ids: np.ndarray) -> pa.Table:
        """Catalog rows for ascending ``row_ids`` (row_id, source_id, vendor_id, original_smiles)."""
        row_ids = np.asarray(row_ids, dtype=np.int64)
        which = np.searchsorted(self._chunk_starts, row_ids, "right") - 1
        parts = []
        for pos in np.unique(which):
            sel = row_ids[which == pos] - self._chunk_starts[pos]
            path = self.path / "catalog_rows" / f"{chunk_name(self._chunk_ids[pos])}.parquet"
            try:
                table = pq.read_table(path, columns=["row_id", "source_id", "vendor_id", "original_smiles"])
            except Exception as exc:
                raise _corrupt(path, f"unreadable: {exc}") from exc
            parts.append(table.take(pa.array(sel)))
        if not parts:
            return pa.table({"row_id": pa.array([], pa.uint64()), "source_id": pa.array([], pa.string()),
                             "vendor_id": pa.array([], pa.string()),
                             "original_smiles": pa.array([], pa.string())})
        return pa.concat_tables(parts)
