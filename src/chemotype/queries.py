"""`scaf cluster`: reference compounds -> scaffold groups (the "queries" artifact).

Files written to the output directory:

    query_members.parquet    one row per valid seed: its group, its scaffold key
    query_scaffolds.parquet  one row per unique reference scaffold, with fingerprint
    rejected.parquet         seeds that could not be used, with the reason
    query_edits.parquet      scaffold keys reachable from the ring references by each
                             edit rule (computed once here; rules are chosen per search)
    manifest.json            settings, input checksum, counts (written last)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import chem, cluster, edits, fpbits, io_tables, manifest
from .config import ChemConfig, make_file_spec
from .errors import ScafError

MEMBERS = "query_members.parquet"
SCAFFOLDS = "query_scaffolds.parquet"
REJECTED = "rejected.parquet"
EDITS = "query_edits.parquet"


def run_cluster(seeds_path, cfg: ChemConfig, out, force: bool = False, log=None) -> dict:
    chem.self_check(cfg.fingerprint)
    spec = make_file_spec(seeds_path, str(seeds_path), {"seed_id": "seed_id", "smiles": "smiles"})
    plan, cols = io_tables.read_all(spec, ["seed_id", "smiles"])
    seed_ids, smiles = cols["seed_id"], cols["smiles"]

    empty = [i + 1 for i, s in enumerate(seed_ids) if s is None or not s.strip()]
    if empty:
        raise ScafError("INPUT_INVALID", f"{len(empty)} seed row(s) have an empty seed_id",
                        hint="Every reference compound needs a non-empty, unique seed_id.",
                        details={"rows": empty[:20]})
    seen: dict[str, int] = {}
    dupes = []
    for i, s in enumerate(seed_ids):
        if s in seen:
            dupes.append({"seed_id": s, "rows": [seen[s], i + 1]})
        else:
            seen[s] = i + 1
    if dupes:
        raise ScafError("INPUT_INVALID", f"{len(dupes)} duplicate seed_id value(s)",
                        hint="Every reference compound needs a non-empty, unique seed_id.",
                        details={"duplicates": dupes[:20]})

    state = {"command": "cluster", "inputs": io_tables.input_identity(plan),
             "chem": cfg.digest, "cluster_threshold": cfg.cluster_threshold.to_json()}
    out, _ = manifest.prepare_output(out, state, force)

    chemistry = chem.Chemistry(cfg.fingerprint)
    valid = []       # (kind code, key bytes, key, kind, row)
    rejected = []    # (row, seed_id, smiles, reason)
    reject_counts = {reason: 0 for reason in chem.REJECT_REASONS}
    for row, (seed_id, smi) in enumerate(zip(seed_ids, smiles), start=1):
        res = chemistry.normalize(smi)
        if res.status != chem.OK:
            rejected.append((row, seed_id, smi, res.status))
            reject_counts[res.status] += 1
        else:
            valid.append((chem.KIND_CODE[res.kind], res.key.encode("utf-8"), res.key, res.kind, row))
    if not valid:
        raise ScafError("NO_VALID_REFERENCES",
                        f"none of the {len(seed_ids)} seed rows produced a usable scaffold",
                        hint="Check the smiles column of the seed file.",
                        details={"rejected": reject_counts})

    unique = sorted({(code, key_b, key, kind) for code, key_b, key, kind, _ in valid})
    ref_of = {(code, key_b): i for i, (code, key_b, _, _) in enumerate(unique)}
    fps = [chemistry.fingerprint(key) for _, _, key, _ in unique]
    words = fpbits.words_from_list(fps)
    counts = fpbits.popcount_rows(words)
    kind_codes = np.array([code for code, _, _, _ in unique], dtype=np.uint8)
    group_of_ref, center_of_group = cluster.cluster_references(
        kind_codes, words, counts, cfg.cluster_threshold)
    width = cluster.group_id_width(len(center_of_group))
    group_ids = [cluster.format_group_id(g, width) for g in range(len(center_of_group))]
    centers = set(int(c) for c in center_of_group)

    scaffolds = pa.table({
        "ref_id": pa.array(range(len(unique)), pa.uint32()),
        "kind": pa.array([kind for _, _, _, kind in unique], pa.string()),
        "reference_key": pa.array([key for _, _, key, _ in unique], pa.string()),
        "group_id": pa.array([group_ids[g] for g in group_of_ref], pa.string()),
        "group_index": pa.array(group_of_ref, pa.uint32()),
        "is_center": pa.array([i in centers for i in range(len(unique))], pa.bool_()),
        "on_bits": pa.array(counts, pa.uint16()),
        "fingerprint": pa.array(fps, pa.binary(fpbits.FP_BYTES)),
    })
    member_rows = []
    for code, key_b, key, kind, row in valid:
        ref = ref_of[(code, key_b)]
        g = int(group_of_ref[ref])
        center = unique[int(center_of_group[g])]
        member_rows.append((g, code, key_b, seed_ids[row - 1], group_ids[g], center[3], center[2],
                            kind, key, smiles[row - 1], row))
    member_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3].encode("utf-8")))
    members = pa.table({
        "group_id": pa.array([r[4] for r in member_rows], pa.string()),
        "center_kind": pa.array([r[5] for r in member_rows], pa.string()),
        "center_key": pa.array([r[6] for r in member_rows], pa.string()),
        "kind": pa.array([r[7] for r in member_rows], pa.string()),
        "reference_key": pa.array([r[8] for r in member_rows], pa.string()),
        "seed_id": pa.array([r[3] for r in member_rows], pa.string()),
        "original_smiles": pa.array([r[9] for r in member_rows], pa.string()),
        "input_row": pa.array([r[10] for r in member_rows], pa.uint64()),
    })
    rejected_table = pa.table({
        "input_row": pa.array([r[0] for r in rejected], pa.uint64()),
        "seed_id": pa.array([r[1] for r in rejected], pa.string()),
        "original_smiles": pa.array([r[2] for r in rejected], pa.string()),
        "error": pa.array([r[3] for r in rejected], pa.string()),
    })
    edit_rows = compute_edit_table([kind for _, _, _, kind in unique], [key for _, _, key, _ in unique],
                                   group_of_ref, edits.RULES)
    edits_table = pa.table({
        "group_index": pa.array([r[0] for r in edit_rows], pa.uint32()),
        "rule": pa.array([r[1] for r in edit_rows], pa.string()),
        "source_ref": pa.array([r[2] for r in edit_rows], pa.uint32()),
        "edited_key": pa.array([r[3] for r in edit_rows], pa.string()),
    })
    manifest.write_parquet_atomic(scaffolds, out / SCAFFOLDS)
    manifest.write_parquet_atomic(members, out / MEMBERS)
    manifest.write_parquet_atomic(rejected_table, out / REJECTED)
    manifest.write_parquet_atomic(edits_table, out / EDITS)

    by_kind = {kind: int((kind_codes == chem.KIND_CODE[kind]).sum()) for kind in chem.KINDS}
    sizes = np.bincount(group_of_ref, minlength=len(group_ids))
    counts_json = {
        "seed_rows": len(seed_ids),
        "valid_seeds": len(valid),
        "rejected_seeds": len(rejected),
        "rejected_by_reason": reject_counts,
        "reference_scaffolds": len(unique),
        "reference_scaffolds_by_kind": by_kind,
        "groups": len(group_ids),
        "largest_group_scaffolds": int(sizes.max()),
        "singleton_groups": int((sizes == 1).sum()),
        "edited_keys": len(edit_rows),
    }
    digest = manifest.digest_obj({
        "chem": cfg.digest,
        "cluster_threshold": [cfg.cluster_threshold.p, cfg.cluster_threshold.q],
        "scaffolds": [[kind, key, int(g)] for (_, _, key, kind), g in zip(unique, group_of_ref)],
    })
    files = {name: manifest.sha256_file(out / name) for name in (MEMBERS, SCAFFOLDS, REJECTED, EDITS)}
    io_tables.check_snapshot(plan)
    manifest.publish(out, {
        "artifact": "queries",
        "digest": digest,
        "chem": cfg.to_json(),
        "cluster_threshold": cfg.cluster_threshold.to_json(),
        "inputs": io_tables.input_identity(plan),
        "group_id_width": width,
        "counts": counts_json,
        "edit_rules_enumerated": list(edits.RULES),
        "files": files,
    })
    return {"out": str(out), "queries_digest": digest, "chem_digest": cfg.digest,
            "cluster_threshold": cfg.cluster_threshold.text, **counts_json}


@dataclass
class QuerySet:
    """The reference scaffolds of a queries artifact, ordered by (kind, key)."""

    path: Path
    manifest: dict
    kinds: list[str]
    keys: list[str]
    kind_codes: np.ndarray     # uint8[Q]
    group_of_ref: np.ndarray   # int64[Q]
    group_ids: list[str]       # by group index
    words: np.ndarray          # uint64[Q, 32]
    counts: np.ndarray         # int64[Q]
    fps: list[bytes]

    @property
    def digest(self) -> str:
        return self.manifest["digest"]

    @classmethod
    def load(cls, path) -> "QuerySet":
        path = Path(path)
        mf = manifest.load_manifest(path, "queries")
        try:
            table = pq.read_table(path / SCAFFOLDS)
        except Exception as exc:
            raise ScafError("INDEX_CORRUPT", f"{path / SCAFFOLDS} is unreadable: {exc}") from exc
        kinds = table.column("kind").to_pylist()
        keys = table.column("reference_key").to_pylist()
        fps = table.column("fingerprint").to_pylist()
        group_of_ref = table.column("group_index").to_numpy().astype(np.int64)
        group_names = table.column("group_id").to_pylist()
        n_groups = mf["counts"]["groups"]
        group_ids = [""] * n_groups
        for g, name in zip(group_of_ref, group_names):
            group_ids[int(g)] = name
        order = [(chem.KIND_CODE[k], key.encode("utf-8")) for k, key in zip(kinds, keys)]
        if not kinds or order != sorted(order) or len(set(order)) != len(order) or "" in group_ids:
            raise ScafError("INDEX_CORRUPT", f"{path / SCAFFOLDS} is empty or not in (kind, key) order")
        words = fpbits.words_from_list(fps)
        return cls(path=path, manifest=mf, kinds=kinds, keys=keys,
                   kind_codes=np.array([chem.KIND_CODE[k] for k in kinds], dtype=np.uint8),
                   group_of_ref=group_of_ref, group_ids=group_ids, words=words,
                   counts=fpbits.popcount_rows(words), fps=fps)

    def edit_table(self, rules) -> list[tuple[int, str, int, str]]:
        """Single edits of the ring references for the enabled rules.

        Rows are (group, rule, source ref, edited key), sorted and unique;
        edited keys are always of kind RING. Read from the table written by
        `scaf cluster`.
        """
        rules = set(rules)
        if not rules:
            return []
        missing = rules - set(self.manifest.get("edit_rules_enumerated", []))
        if missing:
            raise ScafError("CONFIG_MISMATCH",
                            f"the queries directory has no edits for rule(s) {sorted(missing)}",
                            hint="Recreate it with `scaf cluster` using this version of scaf.")
        try:
            table = pq.read_table(self.path / EDITS)
        except Exception as exc:
            raise ScafError("INDEX_CORRUPT", f"{self.path / EDITS} is unreadable: {exc}") from exc
        rows = zip(table["group_index"].to_pylist(), table["rule"].to_pylist(),
                   table["source_ref"].to_pylist(), table["edited_key"].to_pylist())
        return [row for row in rows if row[1] in rules]


def compute_edit_table(kinds, keys, group_of_ref, rules) -> list[tuple[int, str, int, str]]:
    """Enumerate (group, rule, source ref, edited key) for every ring reference."""
    rows = set()
    for rule in rules:
        for ref, (kind, key) in enumerate(zip(kinds, keys)):
            if kind != chem.KIND_RING:
                continue
            for edited in edits.enumerate_edits(rule, key):
                rows.add((int(group_of_ref[ref]), rule, ref, edited))
    return sorted(rows, key=lambda r: (r[0], r[1], r[2], r[3].encode("utf-8")))
