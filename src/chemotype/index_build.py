"""`scaf build`: external catalog -> immutable scaffold index snapshot.

Stage "chunk" (one task per input chunk, parallel): parse and normalize every
row, write its catalog rows, its rejected rows, and a spill file that holds
(kind, key, row_id) of the valid rows partitioned into 256 shards.

Stage "shard" (one task per shard, parallel): gather that shard's rows from
every spill file, sort by (kind, key, row_id), and write the unique scaffold
dictionary, the member row ids with offsets, and the fingerprints ordered by
ON-bit count (computed once per unique scaffold).

The manifest is published once, after the counts of both stages reconcile.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import chem, fpbits, io_tables, keys, manifest
from .config import ChemConfig, FileSpec
from .errors import ScafError
from .parallel import FaultCounter, run_tasks

CATALOG_COLUMNS = ["source_id", "vendor_id", "smiles"]
SPILL_SCHEMA = pa.schema([("kind", pa.uint8()), ("key", pa.binary()), ("row_id", pa.uint64())])
POP_SLOTS = fpbits.FP_BITS + 2  # ON counts 0..2048, plus the end position
UINT32_ROWS = 1 << 32           # catalogs with more rows store member row ids as uint64

_G: dict = {}


def chunk_name(chunk_id: int) -> str:
    return f"chunk-{chunk_id:06d}"


def rejected_table(rows: list[tuple]) -> pa.Table:
    """rows: (row_id, source_id, vendor_id, smiles, input_file, input_row, error)."""
    cols = list(zip(*rows)) if rows else [[]] * 7
    return pa.table({
        "row_id": pa.array(cols[0], pa.uint64()),
        "source_id": pa.array(cols[1], pa.string()),
        "vendor_id": pa.array(cols[2], pa.string()),
        "original_smiles": pa.array(cols[3], pa.string()),
        "input_file": pa.array(cols[4], pa.uint16()),
        "input_row": pa.array(cols[5], pa.uint64()),
        "error": pa.array(cols[6], pa.string()),
    })


def normalize_chunk(chemistry: chem.Chemistry, payload: dict):
    """Read one chunk and classify every row.

    Returns ``(columns, valid, rejected, counts)`` where ``valid`` is a list of
    (index in chunk, kind, key) and ``rejected`` rows are ready for
    :func:`rejected_table`.
    """
    cols = io_tables.read_payload(payload, CATALOG_COLUMNS)
    row0, file_idx, start = payload["row_start"], payload["file"], payload["start_row"]
    valid, rejected = [], []
    counts = {chem.KIND_RING: 0, chem.KIND_ACYCLIC: 0}
    rejects = {reason: 0 for reason in chem.REJECT_REASONS}
    for i, smiles in enumerate(cols["smiles"]):
        res = chemistry.normalize(smiles)
        if res.status == chem.OK:
            valid.append((i, res.kind, res.key))
            counts[res.kind] += 1
        else:
            rejects[res.status] += 1
            rejected.append((row0 + i, cols["source_id"][i], cols["vendor_id"][i], smiles,
                             file_idx, start + i + 1, res.status))
    return cols, valid, rejected, {"ring": counts[chem.KIND_RING], "acyclic": counts[chem.KIND_ACYCLIC],
                                   "rejected": rejects}


def _init_worker(out: str, fingerprint: dict, row_dtype: str, chunk_ids: list[int]) -> None:
    _G.update(out=Path(out), chemistry=chem.Chemistry(fingerprint), row_dtype=np.dtype(row_dtype),
              chunk_ids=chunk_ids)


def _build_chunk(payload: dict) -> dict:
    out: Path = _G["out"]
    cid, n, row0 = payload["chunk_id"], payload["n_rows"], payload["row_start"]
    cols, valid, rejected, counts = normalize_chunk(_G["chemistry"], payload)
    name = chunk_name(cid)
    outputs = [f"catalog_rows/{name}.parquet", f"spill/{name}.arrow"]

    manifest.write_parquet_atomic(pa.table({
        "row_id": pa.array(np.arange(row0, row0 + n, dtype=np.uint64)),
        "source_id": pa.array(cols["source_id"], pa.string()),
        "vendor_id": pa.array(cols["vendor_id"], pa.string()),
        "original_smiles": pa.array(cols["smiles"], pa.string()),
        "chunk_id": pa.array(np.full(n, cid, dtype=np.uint32)),
        "input_file": pa.array(np.full(n, payload["file"], dtype=np.uint16)),
        "input_row": pa.array(np.arange(payload["start_row"] + 1, payload["start_row"] + n + 1, dtype=np.uint64)),
    }), out / outputs[0])
    if rejected:
        outputs.append(f"rejected/{name}.parquet")
        manifest.write_parquet_atomic(rejected_table(rejected), out / outputs[-1])

    shard_cache: dict[tuple[str, str], int] = {}
    by_shard: list[list[tuple[int, bytes, int]]] = [[] for _ in range(keys.N_SHARDS)]
    for i, kind, key in valid:
        shard = shard_cache.get((kind, key))
        key_b = key.encode("utf-8")
        if shard is None:
            shard = shard_cache[(kind, key)] = keys.shard_of(kind, key_b)
        by_shard[shard].append((chem.KIND_CODE[kind], key_b, row0 + i))
    spill = out / outputs[1]
    tmp = spill.with_name(f".{spill.name}.tmp")
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, SPILL_SCHEMA) as writer:
        for rows in by_shard:
            cols3 = list(zip(*rows)) if rows else [[], [], []]
            writer.write_batch(pa.record_batch([
                pa.array(cols3[0], pa.uint8()), pa.array(cols3[1], pa.binary()),
                pa.array(cols3[2], pa.uint64())], schema=SPILL_SCHEMA))
    tmp.replace(spill)
    return {"task": f"chunk-{cid:06d}", "outputs": outputs,
            "result": {"chunk_id": cid, "n_rows": n, "input_sha256": payload["sha256"], **counts}}


def _write_bin(path: Path, array: np.ndarray) -> None:
    manifest.write_bytes_atomic(path, array.tobytes())


def _build_shard(shard: int) -> dict:
    out: Path = _G["out"]
    batches = []
    for cid in _G["chunk_ids"]:
        # A plain file read copies the batch into memory, so it outlives the file handle.
        with pa.OSFile(str(out / "spill" / f"{chunk_name(cid)}.arrow"), "rb") as source:
            batch = pa.ipc.open_file(source).get_batch(shard)
            if batch.num_rows:
                batches.append(batch)
    task = f"shard-{keys.shard_name(shard)}"
    if not batches:
        return {"task": task, "outputs": [], "result": {"shard": shard, "n_keys": 0, "n_rows": 0,
                                                        "ring_keys": 0, "acyclic_keys": 0}}
    table = pa.Table.from_batches(batches).combine_chunks()
    order = pc.sort_indices(table, sort_keys=[("kind", "ascending"), ("key", "ascending"),
                                              ("row_id", "ascending")])
    table = table.take(order).combine_chunks()
    n = table.num_rows
    kind = table.column("kind").chunk(0).to_numpy()
    key = table.column("key").chunk(0)
    row_id = table.column("row_id").chunk(0).to_numpy()
    if n > 1:
        differs = pc.not_equal(key.slice(1), key.slice(0, n - 1)).to_numpy(zero_copy_only=False)
        differs = differs | (kind[1:] != kind[:-1])
        starts = np.concatenate(([0], np.flatnonzero(differs) + 1))
    else:
        starts = np.array([0])
    offsets = np.concatenate((starts, [n])).astype("<u8")
    n_keys = len(starts)
    key_kind = kind[starts]
    key_bytes = key.take(pa.array(starts)).to_pylist()

    chemistry: chem.Chemistry = _G["chemistry"]
    fps = []
    for kb in key_bytes:
        fp = chemistry.fingerprint(kb.decode("utf-8"))
        if fp is None:
            raise ScafError("INTERNAL", f"fingerprint of indexed key {kb!r} could not be recomputed")
        fps.append(fp)
    words = fpbits.words_from_list(fps)
    on_bits = fpbits.popcount_rows(words)
    fp_order = np.lexsort((np.arange(n_keys), on_bits, key_kind))
    popstart = np.zeros((len(chem.KINDS), POP_SLOTS), dtype="<u8")
    sorted_kind, sorted_bits = key_kind[fp_order], on_bits[fp_order]
    for code in range(len(chem.KINDS)):
        lo = int(np.searchsorted(sorted_kind, code, "left"))
        hi = int(np.searchsorted(sorted_kind, code, "right"))
        popstart[code, :POP_SLOTS - 1] = lo + np.searchsorted(
            sorted_bits[lo:hi], np.arange(POP_SLOTS - 1), "left")
        popstart[code, POP_SLOTS - 1] = hi

    sdir = out / "shards" / keys.shard_name(shard)
    sdir.mkdir(parents=True, exist_ok=True)
    manifest.write_arrow_atomic(dict_table(key_kind, [kb.decode("utf-8") for kb in key_bytes],
                                           np.diff(offsets), on_bits), sdir / DICT_FILE)
    _write_bin(sdir / "fp.bin", np.ascontiguousarray(words[fp_order]))
    _write_bin(sdir / "fp_lid.bin", fp_order.astype("<u4"))
    _write_bin(sdir / "popstart.bin", popstart)
    _write_bin(sdir / "members.bin", row_id.astype(_G["row_dtype"]))
    _write_bin(sdir / "offsets.bin", offsets)
    rel = f"shards/{keys.shard_name(shard)}"
    return {"task": task,
            "outputs": [f"{rel}/{name}" for name in SHARD_FILES],
            "result": {"shard": shard, "n_keys": n_keys, "n_rows": n,
                       "ring_keys": int((key_kind == chem.KIND_CODE[chem.KIND_RING]).sum()),
                       "acyclic_keys": int((key_kind == chem.KIND_CODE[chem.KIND_ACYCLIC]).sum())}}


DICT_FILE = "dict.arrow"
SHARD_FILES = (DICT_FILE, "fp.bin", "fp_lid.bin", "popstart.bin", "members.bin", "offsets.bin")


def dict_table(kind_codes, key_list: list[str], member_count, on_bits) -> pa.Table:
    """The shard's key dictionary: rows ordered by (kind, key); local_id is the row number."""
    kinds = pa.DictionaryArray.from_arrays(pa.array(np.asarray(kind_codes, dtype=np.int8)),
                                           pa.array(list(chem.KINDS), pa.string()))
    n = len(key_list)
    return pa.table({
        "kind": kinds,
        "key": pa.array(key_list, pa.string()),
        "local_id": pa.array(np.arange(n, dtype=np.uint32)),
        "member_count": pa.array(np.asarray(member_count).astype(np.uint64)),
        "on_bits": pa.array(np.asarray(on_bits).astype(np.uint16)),
    })


def run_staged(out: Path, ledger: manifest.Ledger, stage: str, tasks: list[tuple[str, object]],
               payloads, func, workers: int, initializer, initargs, log, faults: FaultCounter) -> dict:
    """Run the unfinished tasks of one stage and return every task's result by id.

    ``tasks`` lists (task id, key) for the whole stage; ``payloads`` yields the
    work items of the unfinished ones only.
    """
    results: dict[str, dict] = {}
    for task_id, _ in tasks:
        record = ledger.get(task_id)
        if record is not None:
            results[task_id] = record["result"]
    reused = len(results)
    total = len(tasks)
    workers = max(1, min(workers, total - reused))   # never start more processes than tasks
    log(f"{stage}_start", tasks=total, already_done=reused, workers=workers)
    state = {"done": reused, "last": reused}

    def on_result(res: dict) -> None:
        ledger.register(res["task"], res["result"], res["outputs"])
        results[res["task"]] = res["result"]
        state["done"] += 1
        if state["done"] - state["last"] >= max(1, total // 20) or state["done"] == total:
            state["last"] = state["done"]
            log(f"{stage}_progress", done=state["done"], tasks=total)
        faults.tick()

    run_tasks(payloads, func, on_result, workers, initializer, initargs)
    return {"results": results, "reused": reused}


def run_build(specs: list[FileSpec], cfg: ChemConfig, out, workers: int = 1, chunk_rows: int | None = None,
              force: bool = False, log=lambda *a, **k: None) -> dict:
    chem.self_check(cfg.fingerprint)
    if chunk_rows is None:
        chunk_rows = io_tables.resolve_chunk_rows(None, specs, workers, out, "build")
    log("plan_start", files=len(specs), chunk_rows=chunk_rows)
    clock = [time.monotonic()]

    def lap() -> float:
        now = time.monotonic()
        seconds, clock[0] = now - clock[0], now
        return round(seconds, 3)

    plan = io_tables.plan_inputs(specs, chunk_rows, CATALOG_COLUMNS)
    n_rows = plan["n_rows"]
    row_dtype = "<u4" if n_rows <= UINT32_ROWS else "<u8"   # fixed before any task starts
    identity = io_tables.input_identity(plan)
    state = {"command": "build", "inputs": identity, "chem": cfg.digest, "chunk_rows": chunk_rows}
    out, resumed = manifest.prepare_output(out, state, force)
    for sub in ("catalog_rows", "rejected", "spill", "shards"):
        (out / sub).mkdir(exist_ok=True)
    ledger = manifest.Ledger(out)
    faults = FaultCounter()
    chunk_ids = [c["chunk_id"] for c in plan["chunks"]]
    initargs = (str(out), cfg.fingerprint, row_dtype, chunk_ids)
    log("plan_done", rows=n_rows, chunks=len(chunk_ids), resumed=resumed)

    timings = {"plan_s": lap()}
    chunk_tasks = [(chunk_name(cid), cid) for cid in chunk_ids]
    shard_tasks = [(f"shard-{keys.shard_name(s)}", s) for s in range(keys.N_SHARDS)]
    # Reuse a finished chunk only if it recorded exactly the input this plan expects.
    dropped = ledger.keep_verified({chunk_name(c["chunk_id"]): c["sha256"] for c in plan["chunks"]})
    if dropped:
        log("tasks_recomputed", tasks=dropped[:20], count=len(dropped), reason="input not verified")
        for task, _ in shard_tasks:          # shards are built from the chunks: rebuild them too
            ledger.discard(task)
    done = {cid for task, cid in chunk_tasks if ledger.get(task) is not None}
    stage1 = run_staged(out, ledger, "chunk", chunk_tasks, io_tables.iter_payloads(plan, done),
                        _build_chunk, workers, _init_worker, initargs, log, faults)
    timings["normalize_s"] = lap()
    spill_bytes = sum(f.stat().st_size for f in (out / "spill").glob("*.arrow"))

    todo = [s for task, s in shard_tasks if ledger.get(task) is None]
    stage2 = run_staged(out, ledger, "shard", shard_tasks, todo, _build_shard, workers,
                        _init_worker, initargs, log, faults)

    timings["index_s"] = lap()
    chunks = [stage1["results"][task] for task, _ in chunk_tasks]
    shards = [stage2["results"][task] for task, _ in shard_tasks]
    rejected_by_reason = {reason: sum(c["rejected"][reason] for c in chunks) for reason in chem.REJECT_REASONS}
    counts = {
        "input_rows": n_rows,
        "ring_rows": sum(c["ring"] for c in chunks),
        "acyclic_rows": sum(c["acyclic"] for c in chunks),
        "rejected_rows": sum(rejected_by_reason.values()),
        "rejected_by_reason": rejected_by_reason,
        "unique_scaffolds": sum(s["n_keys"] for s in shards),
        "unique_ring_scaffolds": sum(s["ring_keys"] for s in shards),
        "unique_acyclic_scaffolds": sum(s["acyclic_keys"] for s in shards),
    }
    counts["valid_rows"] = counts["ring_rows"] + counts["acyclic_rows"]
    if sum(c["n_rows"] for c in chunks) != n_rows or counts["valid_rows"] + counts["rejected_rows"] != n_rows:
        raise ScafError("INDEX_CORRUPT", "row counts of the chunk stage do not add up to the input rows",
                        details=counts)
    if sum(s["n_rows"] for s in shards) != counts["valid_rows"]:
        raise ScafError("INDEX_CORRUPT", "member counts of the shards do not add up to the valid rows",
                        details={**counts, "shard_rows": sum(s["n_rows"] for s in shards)})

    shard_files = {}
    for task, s in shard_tasks:
        record = ledger.get(task)
        if record and record["outputs"]:
            shard_files[keys.shard_name(s)] = {
                "n_keys": record["result"]["n_keys"], "n_rows": record["result"]["n_rows"],
                "files": {Path(rel).name: digest for rel, digest in record["outputs"].items()}}
    chem_json = cfg.to_json()
    # The digest identifies the stored rows: file contents *and* how they were read
    # (column mapping, per-file constants). Two builds of the same bytes with different
    # catalog definitions are different indexes.
    digest = manifest.digest_obj({"chem": cfg.digest, "inputs": io_tables.definition_digest_fields(plan)})
    chunk_files = {}
    for task, cid in chunk_tasks:
        outputs = ledger.get(task)["outputs"]
        name = chunk_name(cid)
        chunk_files[cid] = {kind: outputs[f"{kind}/{name}.parquet"] for kind in ("catalog_rows", "rejected")
                            if f"{kind}/{name}.parquet" in outputs}
    io_tables.check_snapshot(plan)
    shutil.rmtree(out / "spill")
    manifest.publish(out, {
        "artifact": "index",
        "digest": digest,
        "chem": chem_json,
        "inputs": identity,
        "chunk_rows": chunk_rows,
        "chunks": [{"chunk_id": c["chunk_id"], "file": c["file"], "row_start": c["row_start"],
                    "n_rows": c["n_rows"], **({"input_sha256": c["sha256"]} if "sha256" in c else {}),
                    "files": chunk_files[c["chunk_id"]]} for c in plan["chunks"]],
        "row_id_dtype": "uint32" if row_dtype == "<u4" else "uint64",
        "n_shards": keys.N_SHARDS,
        "shards": shard_files,
        "counts": counts,
    })
    log("published", out=str(out))
    timings["publish_s"] = lap()
    fresh = not stage1["reused"]
    return {"out": str(out), "index_digest": digest, "chem_digest": cfg.digest, "resumed": resumed,
            "tasks_reused": stage1["reused"] + stage2["reused"], "chunk_rows": chunk_rows,
            "nonempty_shards": len(shard_files), **counts, "timings": timings,
            "rows_per_s": round(n_rows / timings["normalize_s"]) if fresh and timings["normalize_s"] else None,
            "temp_disk_high_water_bytes": spill_bytes}
