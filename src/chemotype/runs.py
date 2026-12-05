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

from . import chem, manifest
from .errors import ScafError
from .queries import QuerySet
from .reference import REASON_NAMES, reason_names

GROUP_HITS = "group_hits.parquet"
EDIT_EVIDENCE = "edit_evidence.parquet"
GROUP_COUNTS = "group_counts.parquet"

PART_SCHEMA = pa.schema([
    ("group_index", pa.uint32()), ("kind_code", pa.uint8()), ("target_key", pa.binary()),
    ("score_num", pa.uint32()), ("score_den", pa.uint32()), ("best_ref", pa.uint32()),
    ("reasons", pa.uint8()), ("member_count", pa.uint64()),
    ("shard_id", pa.int16()), ("local_id", pa.uint32()),
])
EDIT_PART_SCHEMA = pa.schema([
    ("group_index", pa.uint32()), ("kind_code", pa.uint8()), ("target_key", pa.binary()),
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


def finish_run(out: Path, qs: QuerySet, run_id: str, hit_parts: list[Path], edit_parts: list[Path],
               sum_members: bool, extra: dict) -> dict:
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
        "target_key": hits["target_key"].cast(pa.string()),
        "score_num": hits["score_num"],
        "score_den": hits["score_den"],
        "score": pa.array(num.astype(np.float64) / np.maximum(den, 1), pa.float64()),
        "best_reference_key": pa.array([qs.keys[r] for r in best_ref], pa.string()),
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
        "target_key": pa.array([r[2].decode("utf-8") for r in rows], pa.string()),
        "rule": pa.array([r[3] for r in rows], pa.string()),
        "source_key": pa.array([qs.keys[r[4]] for r in rows], pa.string()),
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
    manifest.publish(out, {
        "artifact": "run",
        "run_id": run_id,
        **extra,
        "counts": counts,
        "files": {name: manifest.sha256_file(out / name) for name in (GROUP_HITS, EDIT_EVIDENCE, GROUP_COUNTS)},
    })
    return counts
