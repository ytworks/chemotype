"""`scaf scan`: search raw external files in a single pass, without an index.

The reference side is held in memory: an exact-match dictionary, the keys
reachable by enabled edit rules, and an inverted index over fingerprint bits.

Inverted index (prefix filtering): for a reference with ``a`` ON bits and a
threshold ``p/q``, any hit shares at least ``m = ceil(p*a/q)`` of its bits.
Registering only ``k = a - m + 1`` of them still catches every hit, because a
target that avoids all ``k`` registered bits can share at most ``a - k = m - 1``.
The ``k`` rarest bits (by frequency in the external data) are chosen to keep
the posting lists short. Completeness requires probing with *every* ON bit of
the target, which is what :meth:`Judge.similar` does.

Each worker memoizes the outcome per scaffold key, including "no hit".
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

from . import chem, config, fpbits, io_tables, kernel_cpu, manifest, runs
from .config import FileSpec, RunConfig
from .errors import ScafError
from .index_build import CATALOG_COLUMNS, chunk_name, rejected_table, run_staged
from .parallel import FaultCounter
from .queries import QuerySet
from .reference import IDENTITY, ONE_EDIT, SIMILARITY
from .threshold import Threshold

SAMPLE_ROWS = 2_000         # rows of the first chunk used to estimate bit frequencies
BLOCK_SWITCH_RATIO = 0.25   # auto: use block matching when the inverted index would
                            # make more than this fraction of all pairs candidates
_BAD = "BAD"                # cache marker: key without a usable fingerprint

_W: dict = {}


class Judge:
    """Decides, for one external scaffold, which groups adopt it and why."""

    def __init__(self, qs: QuerySet, thr: Threshold, edit_table, bit_freq=None):
        self.qs, self.thr = qs, thr
        self.exact = {(int(code), key): ref for ref, (code, key) in enumerate(zip(qs.kind_codes, qs.keys))}
        self.edits: dict[str, list[tuple[int, str, int]]] = {}
        for group, rule, source, edited in edit_table:
            self.edits.setdefault(edited, []).append((group, rule, source))
        self.group_refs: dict[tuple[int, int], np.ndarray] = {}
        for ref, (g, code) in enumerate(zip(qs.group_of_ref, qs.kind_codes)):
            self.group_refs.setdefault((int(g), int(code)), []).append(ref)
        self.group_refs = {k: np.array(v, dtype=np.int64) for k, v in self.group_refs.items()}
        self.kind = {}
        for code in range(len(chem.KINDS)):
            ids = np.flatnonzero(qs.kind_codes == code)
            words = np.ascontiguousarray(qs.words[ids])
            a = qs.counts[ids]
            bounds = np.array([thr.bounds(int(x)) for x in a], dtype=np.int64).reshape(-1, 2)
            freq = np.zeros(fpbits.FP_BITS, dtype=np.int64) if bit_freq is None else np.asarray(bit_freq[code])
            postings: list[list[int]] = [[] for _ in range(fpbits.FP_BITS)]
            for pos, ref in enumerate(ids):
                onbits = fpbits.onbits_from_bytes(qs.fps[ref])
                k = len(onbits) - thr.min_common(len(onbits)) + 1
                for bit in sorted(onbits, key=lambda i: (int(freq[i]), i))[:k]:
                    postings[bit].append(pos)
            self.kind[code] = {
                "ids": ids, "words": words, "a": a, "lo": bounds[:, 0], "hi": bounds[:, 1],
                "postings": [np.array(p, dtype=np.int64) for p in postings],
            }

    def candidates(self, code: int, onbits) -> np.ndarray:
        lists = [self.kind[code]["postings"][bit] for bit in onbits]
        lists = [p for p in lists if len(p)]
        if not lists:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(lists))

    def similar(self, code: int, x_words: np.ndarray, b: int, onbits):
        """References at or above the threshold, via the inverted index.

        Returns (reference ids, common bits, number of candidates scored).
        """
        k = self.kind[code]
        cand = self.candidates(code, onbits)
        cand = cand[(k["lo"][cand] <= b) & (b <= k["hi"][cand])]
        if not len(cand):
            return cand, cand, 0
        c = np.bitwise_count(k["words"][cand] & x_words).sum(axis=1, dtype=np.int64)
        ok = (self.thr.p + self.thr.q) * c >= self.thr.p * (k["a"][cand] + b)
        return k["ids"][cand[ok]], c[ok], len(cand)

    def finalize(self, code: int, key: str, x_words: np.ndarray, b: int, sim_refs, sim_c):
        """Merge similarity hits with exact and edit matches into per-group results.

        Returns ``(hits, evidence)``: hits are (group, num, den, best ref,
        reasons) sorted by group; evidence is (group, rule, source ref).
        """
        qs = self.qs
        best: dict[int, tuple[int, int, int]] = {}
        reasons: dict[int, int] = {}
        for ref, c in zip(sim_refs.tolist(), sim_c.tolist()):
            g = int(qs.group_of_ref[ref])
            den = int(qs.counts[ref]) + b - c
            cur = best.get(g)
            if cur is None:
                best[g] = (c, den, ref)
            else:
                left, right = c * cur[1], cur[0] * den
                if left > right or (left == right and ref < cur[2]):
                    best[g] = (c, den, ref)
            reasons[g] = SIMILARITY
        ref = self.exact.get((code, key))
        if ref is not None:
            g = int(qs.group_of_ref[ref])
            if g not in best:
                raise ScafError("INTERNAL", f"exact match {key!r} missing from the similarity hits")
            reasons[g] |= IDENTITY
        evidence = []
        if code == chem.KIND_CODE[chem.KIND_RING]:
            for g, rule, source in self.edits.get(key, ()):
                evidence.append((g, rule, source))
                if g not in best:
                    refs = self.group_refs[(g, code)]
                    c = np.bitwise_count(qs.words[refs] & x_words).sum(axis=1, dtype=np.int64)
                    den = qs.counts[refs] + b - c
                    pick = int(np.lexsort((refs, -(c / den)))[0])
                    best[g] = (int(c[pick]), int(den[pick]), int(refs[pick]))
                reasons[g] = reasons.get(g, 0) | ONE_EDIT
        hits = [(g, best[g][0], best[g][1], best[g][2], reasons[g]) for g in sorted(best)]
        return hits, evidence


def bit_frequencies(chemistry: chem.Chemistry, smiles: list) -> list[list[int]]:
    """Per kind, how many distinct sample scaffolds set each fingerprint bit."""
    freq = np.zeros((len(chem.KINDS), fpbits.FP_BITS), dtype=np.int64)
    seen = set()
    for smi in smiles:
        res = chem.scaffold_key(smi)
        if res.status != chem.OK or (res.kind, res.key) in seen:
            continue
        seen.add((res.kind, res.key))
        fp = chemistry.fingerprint(res.key)
        if fp is not None:
            freq[chem.KIND_CODE[res.kind], fpbits.onbits_from_bytes(fp)] += 1
    return freq.tolist()


def _init_scan(queries_path: str, threshold: str, edit_rules: tuple, bit_freq, strategy: str,
               cache_size: int, out: str) -> None:
    # Initializer arguments stay small (see search._init_search); the edit table is read here.
    qs = QuerySet.load(queries_path)
    _W.update(out=Path(out), strategy=strategy, cache={}, cache_size=cache_size,
              chemistry=chem.Chemistry(qs.manifest["chem"]["fingerprint"]),
              judge=Judge(qs, Threshold.parse(threshold), qs.edit_table(edit_rules), bit_freq))


def _evaluate(judge: Judge, strategy: str, pending: dict, stats: dict) -> dict:
    """Judge the uncached scaffolds of a chunk. ``pending``: (code, key) -> fp bytes."""
    results = {}
    for code in range(len(chem.KINDS)):
        items = [(key, fp) for (c, key), fp in pending.items() if c == code]
        if not items:
            continue
        words = fpbits.words_from_list([fp for _, fp in items])
        bits = fpbits.popcount_rows(words)
        k = judge.kind[code]
        n_refs = len(k["ids"])
        use_block = strategy == "block"
        if strategy == "auto" and n_refs:
            sample = items[:32]
            load = sum(len(judge.candidates(code, fpbits.onbits_from_bytes(fp))) for _, fp in sample)
            use_block = load > BLOCK_SWITCH_RATIO * n_refs * len(sample)
        if use_block and n_refs:
            stats["block_keys"] += len(items)
            r, t, c = kernel_cpu.similarity_hits_unsorted(words, bits, k["words"], k["a"], judge.thr)
            stats["pairs_scored"] += n_refs * len(items)
            order = np.argsort(t, kind="stable")
            r, t, c = k["ids"][r[order]], t[order], c[order]
            cuts = np.searchsorted(t, np.arange(len(items) + 1))
            for i, (key, _) in enumerate(items):
                s, e = cuts[i], cuts[i + 1]
                results[(code, key)] = judge.finalize(code, key, words[i], int(bits[i]), r[s:e], c[s:e])
        else:
            stats["inverted_keys"] += len(items)
            for i, (key, fp) in enumerate(items):
                refs, c, scored = judge.similar(code, words[i], int(bits[i]), fpbits.onbits_from_bytes(fp))
                stats["pairs_scored"] += scored
                results[(code, key)] = judge.finalize(code, key, words[i], int(bits[i]), refs, c)
    return results


def _scan_chunk(payload: dict) -> dict:
    out: Path = _W["out"]
    chemistry: chem.Chemistry = _W["chemistry"]
    judge: Judge = _W["judge"]
    cache: dict = _W["cache"]
    chunk_started = time.monotonic()
    cols = io_tables.read_payload(payload, CATALOG_COLUMNS)
    cid, n, row0 = payload["chunk_id"], payload["n_rows"], payload["row_start"]
    stats = {"unique_keys": 0, "cache_hits": 0, "pairs_scored": 0, "block_keys": 0, "inverted_keys": 0}

    statuses = []                       # per row: (status, code, key)
    rows_of: dict[tuple[int, str], list[int]] = {}
    for i, smiles in enumerate(cols["smiles"]):
        res = chem.scaffold_key(smiles)
        if res.status == chem.OK:
            ck = (chem.KIND_CODE[res.kind], res.key)
            rows_of.setdefault(ck, []).append(i)
            statuses.append(None)
        else:
            statuses.append(res.status)

    stats["unique_keys"] = len(rows_of)
    pending = {}
    for ck in rows_of:
        if ck in cache:
            stats["cache_hits"] += 1
            continue
        fp = chemistry.fingerprint(ck[1])
        if fp is None:
            cache[ck] = _BAD
        else:
            pending[ck] = fp
    if len(cache) + len(pending) > _W["cache_size"]:
        keep = {ck: cache[ck] for ck in rows_of if ck in cache}
        cache.clear()
        cache.update(keep)
    cache.update(_evaluate(judge, _W["strategy"], pending, stats))

    counts = {"ring": 0, "acyclic": 0}
    hit_rows, part_rows, edit_rows = [], [], []
    for ck in sorted(rows_of, key=lambda x: (x[0], x[1].encode("utf-8"))):
        outcome = cache[ck]
        members = rows_of[ck]
        if outcome == _BAD:
            for i in members:
                statuses[i] = chem.COMPUTE_ERROR
            continue
        counts["ring" if ck[0] == chem.KIND_CODE[chem.KIND_RING] else "acyclic"] += len(members)
        hits, evidence = outcome
        if not hits:
            continue
        key_b = ck[1].encode("utf-8")
        for g, num, den, ref, reasons in hits:
            part_rows.append((g, ck[0], key_b, num, den, ref, reasons, len(members), None, None))
        for g, rule, source in evidence:
            edit_rows.append((g, ck[0], key_b, rule, source))
        for i in members:
            hit_rows.append((row0 + i, cols["source_id"][i], cols["vendor_id"][i], cols["smiles"][i],
                             chem.KINDS[ck[0]], ck[1]))

    rejects = {reason: 0 for reason in chem.REJECT_REASONS}
    rejected = []
    for i, status in enumerate(statuses):
        if status is not None:
            rejects[status] += 1
            rejected.append((row0 + i, cols["source_id"][i], cols["vendor_id"][i], cols["smiles"][i],
                             payload["file"], payload["start_row"] + i + 1, status))

    name = chunk_name(cid)
    outputs = []
    if part_rows:
        outputs.append(f"_parts/{name}.hits.parquet")
        manifest.write_parquet_atomic(runs.part_table(part_rows), out / outputs[-1])
        # Rows of one scaffold are contiguous (ordered by kind, key, row_id) and the file is
        # written in small row groups: an export can then read exactly the row range it
        # needs, however large the chunk is (a Parquet input row group is one chunk).
        hit_rows.sort(key=lambda r: (chem.KIND_CODE[r[4]], r[5].encode("utf-8"), r[0]))
        cols6 = list(zip(*hit_rows))
        outputs.append(f"hit_rows/{name}.parquet")
        manifest.write_parquet_atomic(pa.table({
            "row_id": pa.array(cols6[0], pa.uint64()), "source_id": pa.array(cols6[1], pa.string()),
            "vendor_id": pa.array(cols6[2], pa.string()), "original_smiles": pa.array(cols6[3], pa.string()),
            "kind": pa.array(cols6[4], pa.string()), "target_key": pa.array(cols6[5], pa.string()),
        }), out / outputs[-1], row_group_size=runs.HIT_ROWS_GROUP)
    if edit_rows:
        outputs.append(f"_parts/{name}.edits.parquet")
        manifest.write_parquet_atomic(runs.edit_part_table(edit_rows), out / outputs[-1])
    if rejected:
        outputs.append(f"rejected/{name}.parquet")
        manifest.write_parquet_atomic(rejected_table(rejected), out / outputs[-1])
    return {"task": f"scan-{name}", "outputs": outputs,
            "result": {"chunk_id": cid, "n_rows": n, "input_sha256": payload["sha256"], **counts,
                       "rejected": rejects, "hit_rows": len(hit_rows),
                       **stats, "seconds": round(time.monotonic() - chunk_started, 3)}}


def run_scan(queries_path, specs: list[FileSpec], run_cfg: RunConfig, out, strategy: str = "auto",
             workers: int = 1, chunk_rows: int | None = None, cache_size: int = 500_000, force: bool = False,
             log=lambda *a, **k: None) -> dict:
    if chunk_rows is None:
        chunk_rows = io_tables.resolve_chunk_rows(None, specs, workers, out, "scan")
    qs = QuerySet.load(queries_path)
    config.require_runtime_chemistry(qs.manifest["chem"], "queries")
    chem.self_check(qs.manifest["chem"]["fingerprint"])
    log("plan_start", files=len(specs))
    t_start = time.monotonic()
    plan = io_tables.plan_inputs(specs, chunk_rows, CATALOG_COLUMNS)
    identity = io_tables.input_identity(plan)
    # Same definition as an index digest: contents plus column mapping and constants.
    target_digest = manifest.digest_obj({"chem": qs.manifest["chem"]["digest"],
                                         "inputs": io_tables.definition_digest_fields(plan)})
    state = {"command": "scan", "queries": qs.digest, "inputs": identity, "run": run_cfg.digest,
             "chunk_rows": chunk_rows}
    out, resumed = manifest.prepare_output(out, state, force)
    for sub in ("_parts", "hit_rows", "rejected"):
        (out / sub).mkdir(exist_ok=True)
    ledger = manifest.Ledger(out)
    run_id = runs.make_run_id("scan", qs.digest, target_digest, run_cfg.digest)

    chemistry = chem.Chemistry(qs.manifest["chem"]["fingerprint"])
    sample: list = []
    for payload in io_tables.iter_payloads(plan):
        sample = io_tables.read_payload(payload, ["smiles"])["smiles"][:SAMPLE_ROWS]
        break
    bit_freq = bit_frequencies(chemistry, sample)
    edit_table = qs.edit_table(run_cfg.edit_rules)
    log("scan_plan", rows=plan["n_rows"], chunks=len(plan["chunks"]), references=len(qs.keys),
        groups=len(qs.group_ids), threshold=run_cfg.search_threshold.text,
        edit_rules=list(run_cfg.edit_rules), edited_keys=len(edit_table), strategy=strategy, resumed=resumed)

    tasks = [(f"scan-{chunk_name(c['chunk_id'])}", c["chunk_id"]) for c in plan["chunks"]]
    dropped = ledger.keep_verified({f"scan-{chunk_name(c['chunk_id'])}": c["sha256"] for c in plan["chunks"]})
    if dropped:
        log("tasks_recomputed", tasks=dropped[:20], count=len(dropped), reason="input not verified")
    done = {cid for task, cid in tasks if ledger.get(task) is not None}
    initargs = (str(qs.path), run_cfg.search_threshold.text, run_cfg.edit_rules, bit_freq, strategy,
                cache_size, str(out))
    t_plan = time.monotonic()
    stage = run_staged(out, ledger, "scan", tasks, io_tables.iter_payloads(plan, done), _scan_chunk,
                       workers, _init_scan, initargs, log, FaultCounter())
    t_scan = time.monotonic()

    hit_parts, edit_parts, indexed, chunk_files = [], [], [], []
    for (task, chunk_id), chunk in zip(tasks, plan["chunks"]):
        outputs = ledger.get(task)["outputs"]
        files = {}
        for rel, digest in outputs.items():
            if rel.endswith(".hits.parquet"):
                hit_parts.append(out / rel)
                indexed.append((chunk_id, out / rel))
            elif rel.endswith(".edits.parquet"):
                edit_parts.append(out / rel)
            else:
                files[rel.split("/")[0]] = digest          # hit_rows / rejected
        chunk_files.append({"chunk_id": chunk_id, "row_start": chunk["row_start"], "n_rows": chunk["n_rows"],
                            **({"input_sha256": chunk["sha256"]} if "sha256" in chunk else {}), "files": files})
    runs.write_hit_index(out, indexed)
    results = [stage["results"][task] for task, _ in tasks]
    rejected_by_reason = {r: sum(c["rejected"][r] for c in results) for r in chem.REJECT_REASONS}
    compared = {
        "reference_scaffolds": len(qs.keys),
        "input_rows": plan["n_rows"],
        "ring_rows": sum(c["ring"] for c in results),
        "acyclic_rows": sum(c["acyclic"] for c in results),
        "rejected_rows": sum(rejected_by_reason.values()),
        "rejected_by_reason": rejected_by_reason,
        "hit_rows": sum(c["hit_rows"] for c in results),
    }
    compared["external_rows"] = compared["ring_rows"] + compared["acyclic_rows"]
    if compared["external_rows"] + compared["rejected_rows"] != plan["n_rows"]:
        raise ScafError("INTERNAL", "scanned row counts do not add up to the input rows", details=compared)
    io_tables.check_snapshot(plan)
    counts = runs.finish_run(out, qs, run_id, hit_parts, edit_parts, sum_members=True, extra={
        "mode": "scan",
        "queries": {"path": str(qs.path.resolve()), "digest": qs.digest},
        "inputs": identity,
        "chem": qs.manifest["chem"],
        "run_config": run_cfg.to_json(),
        "compared": compared,
        "chunks": chunk_files,
    }, extra_files=(runs.HIT_INDEX,))
    shutil.rmtree(out / "_parts", ignore_errors=True)
    log("published", out=str(out))
    # Load figures depend on worker count and cache state; they are reported, not persisted.
    unique = sum(c["unique_keys"] for c in results)
    worker_seconds = sum(c.get("seconds", 0.0) for c in results)
    timings = {"plan_s": round(t_plan - t_start, 3), "scan_s": round(t_scan - t_plan, 3),
               "write_s": round(time.monotonic() - t_scan, 3)}
    fresh = not stage["reused"]
    load = {
        "timings": timings,
        "rows_per_s": round(plan["n_rows"] / timings["scan_s"]) if fresh and timings["scan_s"] else None,
        "rows_per_s_per_worker": round(plan["n_rows"] / worker_seconds) if worker_seconds else None,
        "scaffold_lookups": unique,
        "cache_hit_rate": round(sum(c["cache_hits"] for c in results) / unique, 4) if unique else 0.0,
        "pairs_scored": sum(c["pairs_scored"] for c in results),
        "keys_via_inverted_index": sum(c["inverted_keys"] for c in results),
        "keys_via_block_matching": sum(c["block_keys"] for c in results),
    }
    return {"out": str(out), "run_id": run_id, "mode": "scan", "strategy": strategy, "resumed": resumed,
            "chunk_rows": chunk_rows,
            "tasks_reused": stage["reused"], "search_threshold": run_cfg.search_threshold.text,
            "edit_rules": list(run_cfg.edit_rules), **compared, **load, **counts}
