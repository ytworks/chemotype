"""`scaf verify` and `scaf inspect`.

verify runs the consistency checks of the design: every input row is
accounted for, every valid row belongs to exactly one scaffold, the counts of
a run equal what expansion would produce. inspect only reads manifests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import FORMAT_VERSION, chem, fpbits, keys, manifest, queries as queries_mod, runs
from .errors import ScafError
from .export import EXPORT_MANIFEST
from .index import Index
from .threshold import Threshold


class _Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, ok: bool, detail: str = "", **data) -> None:
        item = {"name": name, "ok": bool(ok)}
        if detail:
            item["detail"] = detail
        if data:
            item["data"] = data
        self.items.append(item)

    def skip(self, name: str, why: str) -> None:
        self.items.append({"name": name, "ok": None, "detail": f"skipped: {why}"})


def _file_checksums(checks: _Checks, root: Path, files: dict, name: str) -> None:
    bad = [rel for rel, digest in files.items()
           if not (root / rel).is_file() or manifest.sha256_file(root / rel) != digest]
    checks.add(name, not bad, "" if not bad else f"changed or missing: {bad[:5]}", files=len(files))


def _chunk_file_checksums(checks: _Checks, root: Path, mf: dict, deep: bool) -> None:
    """Per-chunk row files (catalog rows, hit rows, rejected rows) against the manifest.

    These files are what a compound export copies from, so an edit to them must not
    go unnoticed. Hashing them reads every byte, hence --deep.
    """
    name = "chunk_file_checksums"
    if mf.get("synthetic"):
        checks.skip(name, "synthetic benchmark index: it has no catalog rows")
        return
    if not deep:
        checks.skip(name, "needs --deep")
        return
    bad, files = [], 0
    for chunk in mf.get("chunks", []):
        for kind, digest in chunk.get("files", {}).items():
            rel = f"{kind}/chunk-{chunk['chunk_id']:06d}.parquet"
            files += 1
            if not (root / rel).is_file() or manifest.sha256_file(root / rel) != digest:
                bad.append(rel)
        extra = [kind for kind in ("catalog_rows", "hit_rows", "rejected")
                 if kind not in chunk.get("files", {})
                 and (root / kind / f"chunk-{chunk['chunk_id']:06d}.parquet").exists()]
        bad += [f"{kind}/chunk-{chunk['chunk_id']:06d}.parquet (not in the manifest)" for kind in extra]
    checks.add(name, not bad, "" if not bad else f"changed, missing or unexpected: {bad[:5]}", files=files)


def _verify_queries(path: Path, mf: dict, deep: bool, checks: _Checks) -> None:
    _file_checksums(checks, path, mf["files"], "file_checksums")
    qs = queries_mod.QuerySet.load(path)
    members = pq.read_table(path / queries_mod.MEMBERS)
    rejected = pq.read_table(path / queries_mod.REJECTED)
    counts = mf["counts"]
    checks.add("seed_rows_accounted",
               members.num_rows + rejected.num_rows == counts["seed_rows"]
               and members.num_rows == counts["valid_seeds"],
               valid=members.num_rows, rejected=rejected.num_rows, seed_rows=counts["seed_rows"])
    group_of = {(k, key): qs.group_ids[int(g)] for k, key, g in zip(qs.kinds, qs.keys, qs.group_of_ref)}
    wrong = sum(1 for g, k, key in zip(members["group_id"].to_pylist(), members["kind"].to_pylist(),
                                       members["reference_key"].to_pylist())
                if group_of.get((k, key)) != g)
    used = set(zip(members["kind"].to_pylist(), members["reference_key"].to_pylist()))
    checks.add("members_match_scaffolds", wrong == 0 and used == set(group_of),
               f"{wrong} member rows point at a wrong group" if wrong else "")
    table = pq.read_table(path / queries_mod.SCAFFOLDS)
    centers = np.array(table["is_center"].to_pylist())
    per_group = np.bincount(qs.group_of_ref[centers], minlength=len(qs.group_ids))
    checks.add("one_center_per_group", bool((per_group == 1).all()) and len(qs.group_ids) == counts["groups"])
    checks.add("on_bits_match_fingerprints",
               bool((qs.counts == table["on_bits"].to_numpy()).all()) and bool((qs.counts > 0).all()))
    if deep:
        chemistry = chem.Chemistry(mf["chem"]["fingerprint"])
        if mf["chem"]["rdkit_version"] != chem.rdkit_version():
            checks.skip("fingerprints_recomputed", "installed RDKit differs from the one recorded")
        else:
            bad = sum(1 for key, fp in zip(qs.keys, qs.fps) if chemistry.fingerprint(key) != fp)
            checks.add("fingerprints_recomputed", bad == 0, f"{bad} fingerprints differ" if bad else "")
            rules = mf.get("edit_rules_enumerated", [])
            stored = [tuple(row) for row in qs.edit_table(rules)]
            fresh = queries_mod.compute_edit_table(qs.kinds, qs.keys, qs.group_of_ref, rules)
            checks.add("edit_table_recomputed", stored == fresh, edited_keys=len(stored))


def _verify_index(path: Path, mf: dict, deep: bool, checks: _Checks) -> None:
    index = Index(path)
    counts = mf["counts"]
    checks.add("input_rows_accounted",
               counts["input_rows"] == counts["ring_rows"] + counts["acyclic_rows"] + counts["rejected_rows"]
               and counts["rejected_rows"] == sum(counts["rejected_by_reason"].values()),
               **{k: counts[k] for k in ("input_rows", "ring_rows", "acyclic_rows", "rejected_rows")})
    catalog_rows = rejected_rows = 0
    missing = []
    for chunk in mf["chunks"]:
        name = f"chunk-{chunk['chunk_id']:06d}.parquet"
        try:
            rows = pq.ParquetFile(path / "catalog_rows" / name).metadata.num_rows
        except (OSError, pa.ArrowInvalid):
            missing.append(name)
            continue
        if rows != chunk["n_rows"]:
            missing.append(name)
        catalog_rows += rows
        rej = path / "rejected" / name
        if rej.exists():
            rejected_rows += pq.ParquetFile(rej).metadata.num_rows
    if mf.get("synthetic"):
        checks.skip("catalog_rows_complete", "synthetic benchmark index: it has no catalog rows")
    else:
        checks.add("catalog_rows_complete", catalog_rows == counts["input_rows"] and not missing,
                   f"bad or missing chunks: {missing[:5]}" if missing else "", rows=catalog_rows)
    checks.add("rejected_rows_complete", rejected_rows == counts["rejected_rows"], rows=rejected_rows)
    _chunk_file_checksums(checks, path, mf, deep)

    total_rows = total_keys = 0
    problems: list[str] = []
    seen = np.zeros(counts["input_rows"], dtype=bool) if deep else None
    member_ids = invalid_members = 0
    for shard_id in index.shard_ids:
        name = keys.shard_name(shard_id)
        try:
            sh = index.open_shard(shard_id)
        except ScafError as exc:
            problems.append(f"{name}: {exc.message}")
            continue
        d = sh.dictionary()
        member_count = d["member_count"].to_numpy()
        offsets = np.asarray(sh.offsets).astype(np.int64)
        if d.num_rows != sh.n_keys or not (np.diff(offsets) == member_count).all() or (member_count < 1).any():
            problems.append(f"{name}: offsets do not match member_count")
        order = [(chem.KIND_CODE[k], key.encode("utf-8"))
                 for k, key in zip(d["kind"].to_pylist(), d["key"].to_pylist())]
        if order != sorted(order) or len(set(order)) != len(order):
            problems.append(f"{name}: dictionary is not strictly (kind, key) ordered")
        if (d["local_id"].to_numpy() != np.arange(sh.n_keys)).any():
            problems.append(f"{name}: local_id is not the row position")
        lid = np.asarray(sh.fp_lid)
        lid_ok = len(np.unique(lid)) == sh.n_keys and (not sh.n_keys or int(lid.max()) == sh.n_keys - 1)
        if not lid_ok:
            problems.append(f"{name}: fp_lid is not a permutation")
        pop = sh.popstart
        pop_ok = (pop[:, 1:] >= pop[:, :-1]).all() and pop[0, 0] == 0 and pop[1, 0] == pop[0, -1]
        if not pop_ok:
            problems.append(f"{name}: popstart is not monotone")
        if deep:
            if any(keys.shard_of(chem.KINDS[code], key_b) != shard_id for code, key_b in order):
                problems.append(f"{name}: a key is stored in the wrong shard")
            if lid_ok and pop_ok:       # these arrays drive indexing and the repeat counts
                bits = fpbits.popcount_rows(np.asarray(sh.words))
                expected = np.concatenate([sh.on_bits(code) for code in range(len(chem.KINDS))])
                on_bits = d["on_bits"].to_numpy()
                if (bits != expected).any() or (bits != on_bits[lid]).any() or (bits < 1).any():
                    problems.append(f"{name}: fingerprint ON counts disagree with popstart/dictionary")
            for fname, digest in mf["shards"][name]["files"].items():
                if manifest.sha256_file(sh.path / fname) != digest:
                    problems.append(f"{name}/{fname}: checksum changed")
            members = np.asarray(sh.members).astype(np.int64)
            per_key_sorted = all((np.diff(members[offsets[i]:offsets[i + 1]]) > 0).all()
                                 for i in range(sh.n_keys))
            if not per_key_sorted:
                problems.append(f"{name}: member row ids are not ascending within a scaffold")
            if len(members) and (members.max() >= len(seen) or members.min() < 0):
                problems.append(f"{name}: member row id out of range")
                valid = (members >= 0) & (members < len(seen))
                invalid_members += len(members) - int(valid.sum())
                members = members[valid]
            member_ids += len(members)
            seen[members] = True
        total_rows += int(member_count.sum())
        total_keys += sh.n_keys
    checks.add("shards_consistent", not problems, "; ".join(problems[:5]), shards=len(index.shard_ids))
    checks.add("member_counts_equal_valid_rows",
               total_rows == counts["ring_rows"] + counts["acyclic_rows"]
               and total_keys == counts["unique_scaffolds"],
               member_rows=total_rows, valid_rows=counts["ring_rows"] + counts["acyclic_rows"],
               scaffolds=total_keys)
    if deep:
        # Counting after all writes handles duplicates both within and across shards.
        distinct_members = int(np.count_nonzero(seen))
        duplicates = member_ids - distinct_members
        rejected_ids = []
        invalid_rejected = 0
        for chunk in mf["chunks"]:
            rej = path / "rejected" / f"chunk-{chunk['chunk_id']:06d}.parquet"
            if rej.exists():
                column = pq.read_table(rej, columns=["row_id"])["row_id"]
                if not pa.types.is_integer(column.type):
                    invalid_rejected += len(column)
                    continue
                invalid_rejected += column.null_count
                ids = column.drop_null().to_numpy()
                valid = (ids >= 0) & (ids < len(seen))
                invalid_rejected += len(ids) - int(valid.sum())
                rejected_ids.append(ids[valid].astype(np.int64, copy=False))
        rejected = np.concatenate(rejected_ids) if rejected_ids else np.zeros(0, np.int64)
        distinct_rejected = np.unique(rejected)
        duplicate_rejected = len(rejected) - len(distinct_rejected)
        overlap = int(seen[distinct_rejected].sum())
        covered = distinct_members + len(distinct_rejected) - overlap
        checks.add("every_row_in_exactly_one_place",
                   not (invalid_members or invalid_rejected or duplicates or duplicate_rejected or overlap)
                   and covered == counts["input_rows"],
                   invalid_members=invalid_members, invalid_rejected=invalid_rejected,
                   duplicate_rejected=duplicate_rejected,
                   duplicate_members=duplicates, valid_and_rejected=overlap, rows_covered=covered)
    else:
        checks.skip("every_row_in_exactly_one_place", "needs --deep")


def _verify_run(path: Path, mf: dict, deep: bool, index_path, checks: _Checks) -> None:
    _file_checksums(checks, path, mf["files"], "file_checksums")
    hits = pq.read_table(path / runs.GROUP_HITS)
    counts = pq.read_table(path / runs.GROUP_COUNTS)
    evidence = pq.read_table(path / runs.EDIT_EVIDENCE)
    thr = Threshold.parse(mf["run_config"]["search_threshold"]["text"])
    group = hits["group_id"].to_pylist()
    kind = hits["kind"].to_pylist()
    key = hits["target_key"].to_pylist()
    num = hits["score_num"].to_numpy().astype(np.int64)
    den = hits["score_den"].to_numpy().astype(np.int64)
    reasons = hits["reasons"].to_numpy().astype(np.int64)
    members = hits["member_count"].to_numpy().astype(np.int64)
    order = [(g, chem.KIND_CODE[k], t.encode("utf-8")) for g, k, t in zip(group, kind, key)]
    checks.add("hits_sorted_and_unique", order == sorted(order) and len(set(order)) == len(order),
               rows=len(order))
    similar = (reasons & 2) != 0
    identical = (reasons & 1) != 0
    above = num * thr.q >= thr.p * den
    checks.add("reasons_match_scores",
               bool(((reasons >= 1) & (reasons <= 7)).all()) and bool((similar == above).all())
               and bool((num[identical] == den[identical]).all()) and bool((den > 0).all())
               and bool((num <= den).all()),
               "SIMILARITY must hold exactly when score >= threshold; IDENTITY implies score 1")
    edit_hits = {(g, k, t) for g, k, t, r in zip(group, kind, key, reasons) if r & 4}
    edit_rows = set(zip(evidence["group_id"].to_pylist(), evidence["kind"].to_pylist(),
                        evidence["target_key"].to_pylist()))
    rules = set(evidence["rule"].to_pylist())
    checks.add("edit_evidence_matches_hits",
               edit_hits == edit_rows and rules <= set(mf["run_config"]["edit_rules"]),
               edit_hits=len(edit_hits), evidence_targets=len(edit_rows))
    names = counts["group_id"].to_pylist()
    scaffold_count = dict.fromkeys(names, 0)
    compound_count = dict.fromkeys(names, 0)
    for g, m in zip(group, members):
        scaffold_count[g] = scaffold_count.get(g, 0) + 1
        compound_count[g] = compound_count.get(g, 0) + int(m)
    checks.add("group_counts_match_hits",
               counts["scaffold_count"].to_pylist() == [scaffold_count[g] for g in names]
               and counts["compound_count"].to_pylist() == [compound_count[g] for g in names]
               and set(group) <= set(names) and len(names) == mf["counts"]["groups"],
               groups=len(names), compound_rows=int(members.sum()))

    if mf["mode"] == "search":
        try:
            index = Index(index_path or mf["index"]["path"])
        except ScafError as exc:
            checks.skip("expansion_counts_match", f"index not usable ({exc.message}); pass --index")
            return
        if index.digest != mf["index"]["digest"]:
            checks.add("expansion_counts_match", False, "the index is not the one this run searched")
            return
        by_shard: dict[int, list[int]] = {}
        for i, shard_id in enumerate(hits["shard_id"].to_pylist()):
            by_shard.setdefault(shard_id, []).append(i)
        local_ids = hits["local_id"].to_pylist()
        bad = 0
        for shard_id in sorted(by_shard):          # one shard open at a time
            try:
                sh = index.open_shard(shard_id)
            except ScafError:
                bad += len(by_shard[shard_id])
                continue
            d = sh.dictionary()
            d_kind, d_key = d["kind"].to_pylist(), d["key"].to_pylist()
            for i in by_shard[shard_id]:
                local_id = local_ids[i]
                if local_id >= sh.n_keys or (d_kind[local_id], d_key[local_id]) != (kind[i], key[i]) \
                        or len(sh.members_of(local_id)) != members[i]:
                    bad += 1
            del sh, d, d_kind, d_key
        checks.add("expansion_counts_match", bad == 0,
                   f"{bad} hits disagree with the index" if bad else "", hits=len(members))
    else:
        # Scan runs: the hit index must add up to the recorded counts (cheap), and with
        # --deep the hit row files must contain exactly what the index says.
        hit_index = runs.HitIndex(path)
        index_rows: dict[tuple[str, str], int] = {}
        per_chunk: dict[tuple[int, str, str], tuple[int, int]] = {}      # -> (first row in file, rows)
        for code, k, chunk_id, start, count in zip(hit_index.kind.tolist(),
                                                   hit_index.key.to_pylist() if hit_index.n else [],
                                                   hit_index.chunk.tolist(), hit_index.start.tolist(),
                                                   hit_index.count.tolist()):
            name = chem.KINDS[code]
            index_rows[(name, k)] = index_rows.get((name, k), 0) + count
            per_chunk[(chunk_id, name, k)] = (start, count)
        expected = {}
        for k, t, m in zip(kind, key, members):
            expected[(k, t)] = int(m)                # the same scaffold has the same rows in every group
        checks.add("expansion_counts_match", index_rows == expected,
                   "" if index_rows == expected else
                   f"{sum(1 for x in expected if index_rows.get(x) != expected[x])} scaffolds disagree with "
                   f"the hit index; {len(set(index_rows) - set(expected))} indexed scaffolds have no hit",
                   scaffolds=len(expected), hit_rows=int(sum(index_rows.values())))
        if deep:
            # Every hit row file must hold exactly the ranges the index describes: rows of a
            # scaffold contiguous, scaffolds in (kind, key) order, row ids ascending within one.
            actual: dict[tuple[int, str, str], tuple[int, int]] = {}
            total, well_formed, all_ids = 0, True, []
            for chunk in mf.get("chunks", []):
                f = path / "hit_rows" / f"chunk-{chunk['chunk_id']:06d}.parquet"
                if not f.exists():
                    continue
                t = pq.read_table(f, columns=["row_id", "kind", "target_key"])
                ids = t["row_id"].to_numpy().astype(np.int64)
                kinds_here, keys_here = t["kind"].to_pylist(), t["target_key"].to_pylist()
                total += len(ids)
                all_ids.append(ids)
                lo, hi = chunk["row_start"], chunk["row_start"] + chunk["n_rows"]
                if len(ids) and (ids.min() < lo or ids.max() >= hi):
                    well_formed = False
                order = [(chem.KIND_CODE[k], tk.encode("utf-8"), int(i)) for k, tk, i in zip(kinds_here, keys_here, ids)]
                if any(a >= b for a, b in zip(order, order[1:])):
                    well_formed = False
                begin = 0
                for i in range(1, len(order) + 1):
                    if i == len(order) or order[i][:2] != order[begin][:2]:
                        actual[(chunk["chunk_id"], kinds_here[begin], keys_here[begin])] = (begin, i - begin)
                        begin = i
            ids = np.concatenate(all_ids) if all_ids else np.zeros(0, dtype=np.int64)
            ok = actual == per_chunk and well_formed and len(np.unique(ids)) == len(ids)
            checks.add("hit_rows_match_index", ok,
                       "" if ok else "hit row files do not contain what the hit index describes", hit_rows=total)
        else:
            checks.skip("hit_rows_match_index", "needs --deep")
        _chunk_file_checksums(checks, path, mf, deep)
        scanned = mf["compared"]
        checks.add("input_rows_accounted",
                   scanned["external_rows"] + scanned["rejected_rows"] == scanned["input_rows"]
                   and scanned["rejected_rows"] == sum(scanned["rejected_by_reason"].values()),
                   **{k: scanned[k] for k in ("input_rows", "external_rows", "rejected_rows")})


def run_verify(path, index=None, deep: bool = False, log=lambda *a, **k: None) -> dict:
    path = Path(path)
    mf = manifest.load_manifest(path)
    artifact = mf.get("artifact")
    checks = _Checks()
    try:
        if artifact == "queries":
            _verify_queries(path, mf, deep, checks)
        elif artifact == "index":
            _verify_index(path, mf, deep, checks)
        elif artifact == "run":
            _verify_run(path, mf, deep, index, checks)
        else:
            raise ScafError("INPUT_INVALID", f"{path} is not a queries, index or run directory")
    except ScafError as exc:
        if exc.code != "INDEX_CORRUPT":
            raise
        checks.add("readable", False, exc.message)
    except (OSError, pa.ArrowInvalid) as exc:
        checks.add("readable", False, str(exc))
    failed = [c for c in checks.items if c["ok"] is False]
    result = {"path": str(path), "artifact": artifact, "deep": deep, "checks": checks.items,
              "passed": sum(1 for c in checks.items if c["ok"] is True),
              "skipped": sum(1 for c in checks.items if c["ok"] is None), "failed": len(failed)}
    if failed:
        raise ScafError("VERIFY_FAILED", f"{len(failed)} of {len(checks.items)} checks failed for {path}",
                        hint="See details.checks. Rebuild the artifact if it was modified or truncated.",
                        details=result)
    return result


def run_inspect(path) -> dict:
    path = Path(path)
    if not path.exists():
        raise ScafError("NOT_FOUND", f"{path} does not exist")
    if (path / manifest.MANIFEST).exists():
        mf = manifest.load_manifest(path)
        summary = {k: v for k, v in mf.items() if k not in ("chunks", "shards", "files")}
        if "chunks" in mf:
            summary["n_chunks"] = len(mf["chunks"])
        if "shards" in mf:
            summary["nonempty_shards"] = len(mf["shards"])
        next_steps = {
            "queries": ["scaf build --catalog catalog.json --out index/",
                        f"scaf search --queries {path} --index index/ --out run/",
                        f"scaf scan --queries {path} --catalog catalog.json --out run/"],
            "index": [f"scaf search --queries queries/ --index {path} --out run/"],
            "run": [f"scaf export --run {path} --level groups --out counts/",
                    f"scaf export --run {path} --level compounds --out hits/"],
        }.get(mf.get("artifact"), [])
        return {"path": str(path), "published": True, "artifact": mf.get("artifact"),
                "manifest": summary, "next_steps": next_steps}
    if (path / EXPORT_MANIFEST).exists():
        export = manifest.read_marker(path / EXPORT_MANIFEST)
        if export.get("artifact") != "export":
            raise ScafError("INPUT_INVALID", f"{path / EXPORT_MANIFEST} does not identify a scaf export")
        if not isinstance(export.get("files"), list):
            raise ScafError("INDEX_CORRUPT", f"{path / EXPORT_MANIFEST} has no valid file list")
        return {"path": str(path), "published": True, "artifact": "export",
                "manifest": export}
    if (path / manifest.STATE).exists():
        state = manifest.read_marker(path / manifest.STATE)
        command = state.get("command")
        if command not in manifest.COMMANDS_WITH_STATE:
            raise ScafError("INPUT_INVALID", f"{path / manifest.STATE} does not identify a scaf command")
        if state.get("format_version") != FORMAT_VERSION:
            raise ScafError("OUTPUT_EXISTS", f"{path} holds a run interrupted by another version of scaf",
                            hint="Finish it with the original version or use --force to start over.")
        return {"path": str(path), "published": False, "artifact": None,
                "interrupted_command": command,
                "tasks_finished": len(list((path / manifest.TASKS).glob("*.json"))),
                "next_steps": [f"rerun the same `scaf {command}` command to resume, "
                               "or add --force to start over"]}
    raise ScafError("INPUT_INVALID", f"{path} was not created by scaf (no manifest.json)")
