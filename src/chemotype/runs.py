"""The run artifact shared by `scaf search` and `scaf scan`.

Both commands reduce their work to the same thing: one row per adopted
(group, external scaffold) with the group maximum, the reference attaining
it, the reason bits and the number of external rows carrying the scaffold.
Writing it here keeps the two paths comparable byte for byte.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import chem, io_tables, manifest
from .errors import ScafError
from .queries import QuerySet
from .reference import REASON_NAMES, reason_names

GROUP_HITS = "group_hits.parquet"
EDIT_EVIDENCE = "edit_evidence.parquet"
GROUP_COUNTS = "group_counts.parquet"
HIT_INDEX = "hit_index.arrow"
HIT_ROWS_GROUP = 65536      # rows per Parquet row group in hit_rows files: the unit an export decodes

PART_SCHEMA = pa.schema([
    ("group_index", pa.uint32()), ("kind_code", pa.uint8()), ("target_key", pa.large_binary()),
    ("score_num", pa.uint32()), ("score_den", pa.uint32()), ("best_ref", pa.uint32()),
    ("reasons", pa.uint8()), ("member_count", pa.uint64()),
    ("shard_id", pa.int16()), ("local_id", pa.uint32()),
])
EDIT_PART_SCHEMA = pa.schema([
    ("group_index", pa.uint32()), ("kind_code", pa.uint8()), ("target_key", pa.large_binary()),
    ("rule", pa.string()), ("source_ref", pa.uint32()),
])


def part_table(rows: list[tuple]) -> pa.Table:
    """rows of PART_SCHEMA order -> table (shard_id/local_id may be None)."""
    cols = list(zip(*rows)) if rows else [[] for _ in PART_SCHEMA]
    return pa.table([pa.array(col, field.type) for col, field in zip(cols, PART_SCHEMA)], schema=PART_SCHEMA)


def edit_part_table(rows: list[tuple]) -> pa.Table:
    cols = list(zip(*rows)) if rows else [[] for _ in EDIT_PART_SCHEMA]
    return pa.table([pa.array(col, field.type) for col, field in zip(cols, EDIT_PART_SCHEMA)],
                    schema=EDIT_PART_SCHEMA)


def make_run_id(mode: str, queries_digest: str, target_digest: str, run_digest: str) -> str:
    """Deterministic: the same search of the same data has the same id."""
    return manifest.digest_obj([mode, queries_digest, target_digest, run_digest])[:16]


def _reason_text(bits: int) -> str:
    return "+".join(reason_names(bits))


def write_hit_index(out: Path, parts: list[tuple[int, Path]]) -> None:
    """Scan runs: where the hit rows of each scaffold are.

    A ``hit_rows/chunk-*.parquet`` file holds the hit rows of one chunk ordered by
    (kind, target_key, row_id), so the rows of a scaffold are one contiguous range
    of it. This table gives, per scaffold and chunk, that range (``row_start``,
    ``row_count``). An export reads exactly the ranges it needs instead of all rows
    of the scaffold or of the chunk. Sorted by (kind, target_key, chunk_id); written
    as a memory-mappable Arrow file.
    """
    tables = []
    for chunk_id, path in parts:
        table = pq.read_table(path, columns=["kind_code", "target_key", "member_count"])
        tables.append(table.append_column("chunk_id", pa.array(np.full(table.num_rows, chunk_id, dtype=np.uint32))))
    schema = pa.schema([("kind_code", pa.uint8()), ("target_key", pa.large_string()), ("chunk_id", pa.uint32()),
                        ("row_start", pa.uint64()), ("row_count", pa.uint64())])
    if not tables:
        manifest.write_arrow_atomic(schema.empty_table(), out / HIT_INDEX)
        return
    # The same (scaffold, chunk) appears once per group that adopted it, always with the same count.
    merged = pa.concat_tables(tables).group_by(["kind_code", "target_key", "chunk_id"], use_threads=False) \
        .aggregate([("member_count", "min"), ("member_count", "max")])
    if not pc.all(pc.equal(merged["member_count_min"], merged["member_count_max"])).as_py():
        raise ScafError("INTERNAL", "a chunk reports two different row counts for one scaffold")
    # Position inside the chunk file: running total in the file's own order (kind, key).
    merged = merged.take(pc.sort_indices(merged, sort_keys=[
        ("chunk_id", "ascending"), ("kind_code", "ascending"), ("target_key", "ascending")])).combine_chunks()
    counts = merged["member_count_min"].to_numpy().astype(np.int64)
    chunk = merged["chunk_id"].to_numpy()
    total = np.cumsum(counts) - counts
    first = np.concatenate(([True], chunk[1:] != chunk[:-1]))
    start = total - np.maximum.accumulate(np.where(first, total, 0))
    merged = merged.append_column("row_start", pa.array(start.astype(np.uint64)))
    merged = merged.take(pc.sort_indices(merged, sort_keys=[
        ("kind_code", "ascending"), ("target_key", "ascending"), ("chunk_id", "ascending")]))
    manifest.write_arrow_atomic(pa.table({
        "kind_code": merged["kind_code"],
        "target_key": merged["target_key"].cast(pa.large_string()),
        "chunk_id": merged["chunk_id"],
        "row_start": merged["row_start"],
        "row_count": merged["member_count_min"],
    }).cast(schema).combine_chunks(), out / HIT_INDEX)


class HitIndex:
    """Read access to hit_index.arrow (memory-mapped, binary-searched)."""

    def __init__(self, run: Path):
        path = Path(run) / HIT_INDEX
        try:
            table = pa.ipc.open_file(pa.memory_map(str(path), "r")).read_all().combine_chunks()
        except Exception as exc:
            raise ScafError("INDEX_CORRUPT", f"{path} is unreadable: {exc}",
                            hint="Rerun `scaf scan` to recreate the run.") from exc
        self.n = table.num_rows
        self.kind = table["kind_code"].to_numpy() if self.n else np.zeros(0, dtype=np.uint8)
        self.key = table["target_key"].chunk(0) if self.n else None
        self.chunk = table["chunk_id"].to_numpy() if self.n else np.zeros(0, dtype=np.uint32)
        self.count = table["row_count"].to_numpy().astype(np.int64) if self.n else np.zeros(0, dtype=np.int64)
        self.start = table["row_start"].to_numpy().astype(np.int64) if self.n else np.zeros(0, dtype=np.int64)

    def _bound(self, want: tuple[int, bytes], upper: bool) -> int:
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            here = (int(self.kind[mid]), self.key[mid].as_py().encode("utf-8"))
            if here < want or (upper and here == want):
                lo = mid + 1
            else:
                hi = mid
        return lo

    def chunks_of(self, kind: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(chunk ids ascending, hit rows of this scaffold in each, its first row in each file)."""
        want = (chem.KIND_CODE[kind], key.encode("utf-8"))
        start, stop = self._bound(want, False), self._bound(want, True)
        return self.chunk[start:stop], self.count[start:stop], self.start[start:stop]


def finish_run(out: Path, qs: QuerySet, run_id: str, hit_parts: list[Path], edit_parts: list[Path],
               sum_members: bool, extra: dict, extra_files: tuple = (), input_plan: dict | None = None) -> dict:
    """Merge per-task parts into the final tables and publish the run.

    ``sum_members`` is True for scans, where the same (group, scaffold) shows
    up once per chunk and its row counts add up.
    """
    hits = pa.concat_tables([pq.read_table(p, schema=PART_SCHEMA) for p in hit_parts]) \
        if hit_parts else part_table([])
    if sum_members and hits.num_rows:
        hits = hits.group_by(["group_index", "kind_code", "target_key"], use_threads=False).aggregate([
            ("score_num", "min"), ("score_num", "max"), ("score_den", "min"), ("score_den", "max"),
            ("best_ref", "min"), ("best_ref", "max"), ("reasons", "min"), ("reasons", "max"),
            ("member_count", "sum")])
        for name in ("score_num", "score_den", "best_ref", "reasons"):
            if not pc.all(pc.equal(hits[f"{name}_min"], hits[f"{name}_max"])).as_py():
                raise ScafError("INTERNAL", f"chunks disagree on {name} for the same scaffold")
        n = hits.num_rows
        hits = pa.table({
            "group_index": hits["group_index"], "kind_code": hits["kind_code"],
            "target_key": hits["target_key"], "score_num": hits["score_num_min"],
            "score_den": hits["score_den_min"], "best_ref": hits["best_ref_min"],
            "reasons": hits["reasons_min"], "member_count": hits["member_count_sum"],
            "shard_id": pa.nulls(n, pa.int16()), "local_id": pa.nulls(n, pa.uint32()),
        }).cast(PART_SCHEMA)
    hits = hits.take(pc.sort_indices(hits, sort_keys=[
        ("group_index", "ascending"), ("kind_code", "ascending"), ("target_key", "ascending")]))
    hits = hits.combine_chunks()
    n = hits.num_rows
    group_index = hits["group_index"].to_numpy() if n else np.zeros(0, dtype=np.uint32)
    kind_code = hits["kind_code"].to_numpy() if n else np.zeros(0, dtype=np.uint8)
    if n > 1:
        key = hits["target_key"].chunk(0)
        same = (group_index[1:] == group_index[:-1]) & (kind_code[1:] == kind_code[:-1]) & \
            pc.equal(key.slice(1), key.slice(0, n - 1)).to_numpy(zero_copy_only=False)
        if same.any():
            raise ScafError("INTERNAL", "duplicate (group, kind, target_key) in the merged hits")
    reasons = hits["reasons"].to_numpy() if n else np.zeros(0, dtype=np.uint8)
    num = hits["score_num"].to_numpy() if n else np.zeros(0, dtype=np.uint32)
    den = hits["score_den"].to_numpy() if n else np.zeros(0, dtype=np.uint32)
    members = hits["member_count"].to_numpy() if n else np.zeros(0, dtype=np.uint64)
    best_ref = hits["best_ref"].to_numpy() if n else np.zeros(0, dtype=np.uint32)
    reason_text = {bits: _reason_text(bits) for bits in range(8)}
    final = pa.table({
        "run_id": pa.array([run_id] * n, pa.string()),
        "group_id": pa.array([qs.group_ids[g] for g in group_index], pa.string()),
        "kind": pa.array([chem.KINDS[c] for c in kind_code], pa.string()),
        "target_key": hits["target_key"].cast(pa.large_string()),
        "score_num": hits["score_num"],
        "score_den": hits["score_den"],
        "score": pa.array(num.astype(np.float64) / np.maximum(den, 1), pa.float64()),
        "best_reference_key": pa.array([qs.keys[r] for r in best_ref], pa.large_string()),
        "reasons": hits["reasons"],
        "reason_names": pa.array([reason_text[int(b)] for b in reasons], pa.string()),
        "member_count": hits["member_count"],
        "shard_id": hits["shard_id"],
        "local_id": hits["local_id"],
    })
    manifest.write_parquet_atomic(final, out / GROUP_HITS)

    edits = pa.concat_tables([pq.read_table(p, schema=EDIT_PART_SCHEMA) for p in edit_parts]) \
        if edit_parts else edit_part_table([])
    rows = sorted(set(zip(edits["group_index"].to_pylist(), edits["kind_code"].to_pylist(),
                          edits["target_key"].to_pylist(), edits["rule"].to_pylist(),
                          edits["source_ref"].to_pylist())),
                  key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
    manifest.write_parquet_atomic(pa.table({
        "run_id": pa.array([run_id] * len(rows), pa.string()),
        "group_id": pa.array([qs.group_ids[r[0]] for r in rows], pa.string()),
        "kind": pa.array([chem.KINDS[r[1]] for r in rows], pa.string()),
        "target_key": pa.array([r[2].decode("utf-8") for r in rows], pa.large_string()),
        "rule": pa.array([r[3] for r in rows], pa.string()),
        "source_key": pa.array([qs.keys[r[4]] for r in rows], pa.large_string()),
    }), out / EDIT_EVIDENCE)

    n_groups = len(qs.group_ids)
    scaffold_count = np.bincount(group_index, minlength=n_groups).astype(np.uint64)
    compound_count = np.zeros(n_groups, dtype=np.uint64)
    np.add.at(compound_count, group_index, members)
    manifest.write_parquet_atomic(pa.table({
        "run_id": pa.array([run_id] * n_groups, pa.string()),
        "group_id": pa.array(qs.group_ids, pa.string()),
        "scaffold_count": pa.array(scaffold_count),
        "compound_count": pa.array(compound_count),
    }), out / GROUP_COUNTS)

    by_reason = {name: int(((reasons & bit) != 0).sum()) for bit, name in REASON_NAMES.items()}
    counts = {
        "groups": n_groups,
        "groups_with_hits": int((scaffold_count > 0).sum()),
        "group_scaffold_hits": n,
        "group_compound_rows": int(compound_count.sum()),
        "hits_by_reason": by_reason,
        "edit_only_hits": int((reasons == 4).sum()),
        "edit_evidence_rows": len(rows),
    }
    files = {name: manifest.sha256_file(out / name)
             for name in (GROUP_HITS, EDIT_EVIDENCE, GROUP_COUNTS, *extra_files)}
    if input_plan is not None:
        io_tables.check_snapshot(input_plan)  # a scan's input may have changed during the merge
    manifest.publish(out, {
        "artifact": "run",
        "run_id": run_id,
        **extra,
        "counts": counts,
        "files": files,
    })
    return counts
