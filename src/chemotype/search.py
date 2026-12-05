"""`scaf search`: threshold search of a persistent index.

One task per shard. Inside a shard the similarity kernel yields every
(reference, external scaffold) pair at or above the threshold; those are
reduced to the maximum per (group, scaffold). Exact matches and single-edit
matches are looked up separately in the shard's key dictionary - by key, never
by fingerprint - and their reason bits are merged in. A scaffold adopted by an
edit alone is scored against every reference of the group so the sub-threshold
maximum is still reported.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import chem, config, fpbits, kernel_cpu, keys, manifest, reference, runs
from .errors import ScafError
from .index import Index
from .index_build import run_staged
from .parallel import FaultCounter
from .queries import QuerySet
from .reference import IDENTITY, ONE_EDIT, SIMILARITY
from .threshold import Threshold

PAIRS_PER_WORKER = 25_000_000

# Rough single-device and per-core scoring rates, used only by --engine auto to decide
# which engine finishes first. Measured on RTX PRO 6000 Blackwell / AVX-512 hosts.
AUTO_GPU_PAIRS_PER_S = 1.3e10   # end to end per device, including reading and uploading the index
AUTO_CPU_PAIRS_PER_S = {"avx512vpopcntdq": 1.5e8, "avx2": 5.0e7, "popcnt": 4.0e7, "generic": 1.2e7, "numpy": 1.0e7}
AUTO_GPU_START_S = 2.0          # importing CuPy and compiling kernels

_S: dict = {}


class SearchContext:
    """Reference-side lookup structures shared by every shard task."""

    def __init__(self, qs: QuerySet, thr: Threshold, edit_table):
        self.qs = qs
        self.thr = thr
        self.kind_refs = {}
        for code in range(len(chem.KINDS)):
            ids = np.flatnonzero(qs.kind_codes == code)
            ids = ids[np.argsort(qs.counts[ids], kind="stable")]  # by ON count, then key
            self.kind_refs[code] = (ids, np.ascontiguousarray(qs.words[ids]), qs.counts[ids])
        self.group_refs: dict[tuple[int, int], np.ndarray] = {}
        for ref, (g, code) in enumerate(zip(qs.group_of_ref, qs.kind_codes)):
            self.group_refs.setdefault((int(g), int(code)), []).append(ref)
        self.group_refs = {k: np.array(v, dtype=np.int64) for k, v in self.group_refs.items()}
        self.edit_table = [tuple(e) for e in edit_table]
        self.exact_by_shard: dict[int, list] = {}
        for ref, (kind, key) in enumerate(zip(qs.kinds, qs.keys)):
            shard = keys.shard_of(kind, key.encode("utf-8"))
            self.exact_by_shard.setdefault(shard, []).append((kind, key, ref))
        self.edits_by_shard: dict[int, list] = {}
        for group, rule, source, edited in self.edit_table:
            shard = keys.shard_of(chem.KIND_RING, edited.encode("utf-8"))
            self.edits_by_shard.setdefault(shard, []).append((chem.KIND_RING, edited, group, rule, source))

    def best_in_group(self, group: int, code: int, x_words: np.ndarray, b: int):
        """Maximum score of one target against every same-kind reference of a group."""
        refs = self.group_refs[(group, code)]
        c = np.bitwise_count(self.qs.words[refs] & x_words).sum(axis=1, dtype=np.int64)
        den = self.qs.counts[refs] + b - c
        pick = int(np.lexsort((refs, -(c / den)))[0])
        return int(c[pick]), int(den[pick]), int(refs[pick])


def _search_shard(shard: int) -> dict:
    if "error" in _S:
        raise _S["error"]
    index: Index = _S["index"]
    ctx: SearchContext = _S["ctx"]
    engine: str = _S["engine"]
    out: Path = _S["out"]
    qs, thr = ctx.qs, ctx.thr
    sh = index.open_shard(shard)
    name = keys.shard_name(shard)
    task = f"search-{name}"
    stats = {"shard": shard, "scaffolds": sh.n_keys, "pairs_within_bounds": 0, "pairs_possible": 0,
             "gpu_blocks_on_cpu": 0, "gpu_pool_bytes": 0}

    if engine == "reference":
        hit_rows, edit_rows = _reference_shard(sh, ctx)
    else:
        hit_rows, edit_rows = _kernel_shard(sh, ctx, engine, stats)

    outputs = []
    if len(hit_rows):
        outputs.append(f"_parts/{name}.hits.parquet")
        table = hit_rows if isinstance(hit_rows, pa.Table) else runs.part_table(hit_rows)
        manifest.write_parquet_atomic(table, out / outputs[-1])
    if edit_rows:
        outputs.append(f"_parts/{name}.edits.parquet")
        manifest.write_parquet_atomic(runs.edit_part_table(edit_rows), out / outputs[-1])
    stats["hits"] = len(hit_rows)
    if engine == "gpu":
        from . import kernel_gpu
        stats["gpu_pool_bytes"] = kernel_gpu.get_backend().pool_bytes()
    return {"task": task, "outputs": outputs, "result": stats}


def _kernel_shard(sh, ctx: SearchContext, engine: str, stats: dict):
    qs, thr = ctx.qs, ctx.thr
    parts = []
    for code in range(len(chem.KINDS)):
        lo, hi = sh.kind_range(code)
        ref_ids, ref_words, a = ctx.kind_refs[code]
        if hi == lo or len(ref_ids) == 0:
            continue
        b = sh.on_bits(code)
        if engine == "gpu":
            from . import kernel_gpu
            # A plain read into page-locked memory is much faster to upload than a memory map.
            targets = kernel_gpu.get_backend().read_pinned(
                sh.path / "fp.bin", lo * fpbits.FP_BYTES, (hi - lo) * fpbits.FP_BYTES
            ).view(fpbits.WORD_DTYPE).reshape(-1, fpbits.FP_WORDS)
        else:
            targets = sh.words[lo:hi]
        stats["pairs_possible"] += (hi - lo) * len(ref_ids)
        pop = sh.popstart[code].astype(np.int64)
        b_lo = (thr.p * a + thr.q - 1) // thr.q
        b_hi = (thr.q * a) // thr.p
        stats["pairs_within_bounds"] += int((pop[np.minimum(b_hi, 2048) + 1] - pop[np.minimum(b_lo, 2049)]).sum())
        if engine == "gpu":
            r, t, c = kernel_gpu.similarity_hits(targets, b, ref_words, a, thr, stats=stats,
                                                 group=qs.group_of_ref[ref_ids], rank=ref_ids)
        else:
            r, t, c = kernel_cpu.similarity_hits(targets, b, ref_words, a, thr)
        if len(r):
            ref = ref_ids[r]
            parts.append((qs.group_of_ref[ref], t + lo, ref, c, a[r] + b[t] - c))
    if parts:
        group, row, ref, num, den = (np.concatenate(x) for x in zip(*parts))
        keep = kernel_cpu.best_per_group(group, row, ref, num, den)
        group, row, ref, num, den = group[keep], row[keep], ref[keep], num[keep], den[keep]
    else:
        group = row = ref = num = den = np.zeros(0, dtype=np.int64)
    lid = np.asarray(sh.fp_lid)[row].astype(np.int64) if len(row) else np.zeros(0, dtype=np.int64)
    reasons = np.full(len(group), SIMILARITY, dtype=np.uint8)

    exact = ctx.exact_by_shard.get(sh.shard, [])
    edit_lookups = ctx.edits_by_shard.get(sh.shard, [])
    if not len(group) and not exact and not edit_lookups:
        return [], []
    n_acyclic = sh.n_acyclic
    pair_key = group * sh.n_keys + lid
    pair_order = np.argsort(pair_key, kind="stable")
    pair_sorted = pair_key[pair_order]

    def find(g: int, local_id: int) -> int | None:
        want = g * sh.n_keys + local_id
        pos = int(np.searchsorted(pair_sorted, want))
        if pos < len(pair_sorted) and pair_sorted[pos] == want:
            return int(pair_order[pos])
        return None

    for kind in chem.KINDS:
        entries = [e for e in exact if e[0] == kind]
        if not entries:
            continue
        for (_, key, ref_id), local_id in zip(entries, sh.find_keys(kind, [e[1] for e in entries])):
            if local_id is None:
                continue
            pos = find(int(qs.group_of_ref[ref_id]), local_id)
            if pos is None:
                raise ScafError("INTERNAL", f"exact match {key!r} missing from the similarity hits")
            reasons[pos] |= IDENTITY

    extra_rows = {}   # (group, local_id) -> (num, den, ref)
    edit_rows = []
    if edit_lookups:
        inverse = np.empty(sh.n_keys, dtype=np.int64)
        inverse[np.asarray(sh.fp_lid)] = np.arange(sh.n_keys)
        code = chem.KIND_CODE[chem.KIND_RING]
        ring_bits = None
        found = sh.find_keys(chem.KIND_RING, [e[1] for e in edit_lookups])
        for (_, key, g, rule, source), local_id in zip(edit_lookups, found):
            if local_id is None:
                continue
            edit_rows.append((g, code, key.encode("utf-8"), rule, source))
            pos = find(g, local_id)
            if pos is not None:
                reasons[pos] |= ONE_EDIT
            elif (g, local_id) not in extra_rows:
                fp_row = int(inverse[local_id])
                if ring_bits is None:
                    ring_bits = sh.on_bits(code)
                b_x = int(ring_bits[fp_row - sh.kind_range(code)[0]])
                extra_rows[(g, local_id)] = ctx.best_in_group(g, code, np.asarray(sh.words[fp_row]), b_x)

    all_lids = np.concatenate((lid, np.array([k[1] for k in extra_rows], dtype=np.int64)))
    if not len(all_lids):
        return [], edit_rows
    taken = sh.dictionary().select(["key", "member_count"]).take(pa.array(all_lids))
    extra = list(extra_rows.values())

    def column(main, position, dtype):
        return pa.array(np.concatenate((main, np.array([e[position] for e in extra], dtype=np.int64))), dtype)

    n_rows = len(all_lids)
    table = pa.table([
        pa.array(np.concatenate((group, np.array([k[0] for k in extra_rows], dtype=np.int64))), pa.uint32()),
        pa.array((all_lids >= n_acyclic).astype(np.uint8)),
        taken.column("key").combine_chunks().cast(pa.binary()),
        column(num, 0, pa.uint32()), column(den, 1, pa.uint32()), column(ref, 2, pa.uint32()),
        pa.array(np.concatenate((reasons, np.full(len(extra), ONE_EDIT, dtype=np.uint8)))),
        taken.column("member_count").combine_chunks(),
        pa.array(np.full(n_rows, sh.shard, dtype=np.int16)),
        pa.array(all_lids.astype(np.uint32)),
    ], schema=runs.PART_SCHEMA)
    return table, edit_rows


def _reference_shard(sh, ctx: SearchContext):
    """Oracle path: every scaffold of the shard through reference.judge."""
    qs = ctx.qs
    dictionary = sh.dictionary()
    kinds = dictionary.column("kind").to_pylist()
    key_list = dictionary.column("key").to_pylist()
    counts = dictionary.column("member_count").to_pylist()
    inverse = np.empty(sh.n_keys, dtype=np.int64)
    inverse[np.asarray(sh.fp_lid)] = np.arange(sh.n_keys)
    targets = [(kinds[i], key_list[i], np.asarray(sh.words[int(inverse[i])]).tobytes())
               for i in range(sh.n_keys)]
    lid_of = {(kinds[i], key_list[i]): i for i in range(sh.n_keys)}
    refs = [reference.RefScaffold(k, key, fp, int(g))
            for k, key, fp, g in zip(qs.kinds, qs.keys, qs.fps, qs.group_of_ref)]
    ref_of = {(k, key): i for i, (k, key) in enumerate(zip(qs.kinds, qs.keys))}
    table = [(g, rule, qs.keys[src], chem.KIND_RING, edited) for g, rule, src, edited in ctx.edit_table]
    hits, evidence = reference.judge(refs, targets, ctx.thr.p, ctx.thr.q, table)
    rows = []
    for h in hits:
        local_id = lid_of[(h.kind, h.key)]
        rows.append((h.group, chem.KIND_CODE[h.kind], h.key.encode("utf-8"), h.score_num, h.score_den,
                     ref_of[(h.kind, h.best_reference_key)], h.reasons, counts[local_id], sh.shard, local_id))
    edit_rows = [(e.group, chem.KIND_CODE[e.kind], e.key.encode("utf-8"), e.rule, ref_of[(e.kind, e.source_key)])
                 for e in evidence]
    return rows, edit_rows


def _init_search(index_path: str, queries_path: str, threshold: str, edit_rules: tuple, engine: str,
                 out: str, device_queue=None) -> None:
    _S.clear()
    if engine == "gpu":
        from . import kernel_gpu
        try:
            kernel_gpu.use_device(device_queue.get())    # one device per worker process
        except ScafError as exc:
            # Raised from the first task instead: an exception in a pool initializer would
            # only surface as "a worker process died".
            _S["error"] = exc
            return
    # Keep initializer arguments tiny: a large pickle makes the parent wait for each
    # spawned worker to boot before it can start the next one. The edit table is read here.
    qs = QuerySet.load(queries_path)
    _S.update(index=Index(index_path), engine=engine, out=Path(out),
              ctx=SearchContext(qs, Threshold.parse(threshold), qs.edit_table(edit_rules)))


def choose_engine(requested: str, pairs: int, workers: int, gpu_devices: str, gpu_count: int):
    """Resolve --engine to (engine, devices, reason)."""
    if requested in ("cpu", "reference"):
        return requested, [], f"--engine {requested}"
    from . import gpuinfo
    if requested == "gpu":
        return "gpu", gpuinfo.select_devices(gpu_devices, gpu_count), "--engine gpu"
    import importlib.util
    if importlib.util.find_spec("cupy") is None:
        # NVML can list GPUs on a machine whose scaf has no GPU backend at all.
        return "cpu", [], "auto: CuPy is not installed (CPU build)"
    variant = kernel_cpu.kernel_info().get("native_variant", "numpy") \
        if kernel_cpu.active_kernel() == "native" else "numpy"
    cpu_workers = max(1, min(workers, 1 + pairs // PAIRS_PER_WORKER))
    cpu_s = pairs / (AUTO_CPU_PAIRS_PER_S.get(variant, 1.0e7) * cpu_workers)
    try:
        devices = gpuinfo.select_devices(gpu_devices, gpu_count)
    except ScafError as exc:
        if exc.code != "GPU_UNAVAILABLE":
            raise
        return "cpu", [], f"auto: no GPU to use ({exc.message})"
    gpu_s = AUTO_GPU_START_S + pairs / (AUTO_GPU_PAIRS_PER_S * len(devices))
    estimate = f"estimated {cpu_s:.1f} s on {cpu_workers} CPU worker(s) vs {gpu_s:.1f} s on {len(devices)} GPU(s)"
    if gpu_s < cpu_s:
        return "gpu", devices, f"auto: {estimate}"
    return "cpu", [], f"auto: {estimate}"


def run_search(queries_path, index_path, run_cfg: config.RunConfig, out, engine: str = "cpu",
               workers: int = 1, force: bool = False, log=lambda *a, **k: None,
               gpu_devices: str = "auto", gpu_count: int = 1) -> dict:
    qs = QuerySet.load(queries_path)
    index = Index(index_path)
    config.require_same_chemistry(qs.manifest["chem"], index.manifest["chem"], "queries", "index")
    if run_cfg.edit_rules:
        config.require_runtime_chemistry(qs.manifest["chem"], "queries")
    pairs = index.manifest["counts"]["unique_scaffolds"] * len(qs.keys)
    requested = engine
    cpu_workers = workers
    engine, devices, engine_reason = choose_engine(requested, pairs, workers, gpu_devices, gpu_count)
    device_queue = None
    if engine == "gpu":
        import multiprocessing
        workers = len(devices)                       # one process per device
        device_queue = multiprocessing.get_context("spawn").Queue()
        for device in devices:
            device_queue.put(device)
    else:
        # Starting a worker costs about as much as scoring tens of millions of pairs.
        workers = max(1, min(workers, 1 + pairs // PAIRS_PER_WORKER))
    # The engine is not part of the state: every engine gives the same tables, so a run
    # interrupted on one engine may be resumed on another.
    state = {"command": "search", "queries": qs.digest, "index": index.digest, "run": run_cfg.digest}
    out, resumed = manifest.prepare_output(out, state, force)
    (out / "_parts").mkdir(exist_ok=True)
    ledger = manifest.Ledger(out)
    run_id = runs.make_run_id("search", qs.digest, index.digest, run_cfg.digest)
    log("search_plan", shards=len(index.shard_ids), references=len(qs.keys), groups=len(qs.group_ids),
        threshold=run_cfg.search_threshold.text, edit_rules=list(run_cfg.edit_rules), engine=engine,
        resumed=resumed)

    tasks = [(f"search-{keys.shard_name(s)}", s) for s in index.shard_ids]
    todo = [s for task, s in tasks if ledger.get(task) is None]
    initargs = (str(index.path), str(qs.path), run_cfg.search_threshold.text, run_cfg.edit_rules,
                engine, str(out), device_queue)
    started = time.monotonic()
    faults = FaultCounter()
    try:
        stage = run_staged(out, ledger, "search", tasks, todo, _search_shard, workers, _init_search,
                           initargs, log, faults)
    except ScafError as exc:
        if not (requested == "auto" and engine == "gpu" and exc.code == "GPU_UNAVAILABLE"):
            raise
        # auto promised a result, not a GPU: the device or CuPy failed to start, so finish
        # on the CPU. Shards the GPU already finished are kept (the tables are the same).
        log("engine_fallback", reason=exc.message)
        engine, devices = "cpu", []
        engine_reason = f"auto: GPU could not be started ({exc.message}); used the CPU"
        workers = max(1, min(cpu_workers, 1 + pairs // PAIRS_PER_WORKER))
        todo = [s for task, s in tasks if ledger.get(task) is None]
        initargs = (str(index.path), str(qs.path), run_cfg.search_threshold.text, run_cfg.edit_rules,
                    engine, str(out), None)
        stage = run_staged(out, ledger, "search", tasks, todo, _search_shard, workers, _init_search,
                           initargs, log, faults)
    score_s = time.monotonic() - started

    hit_parts, edit_parts = [], []
    for task, _ in tasks:
        for rel in ledger.get(task)["outputs"]:
            (hit_parts if rel.endswith(".hits.parquet") else edit_parts).append(out / rel)
    results = list(stage["results"].values())
    work = {
        "pairs_possible": sum(r["pairs_possible"] for r in results),
        "pairs_within_bounds": sum(r["pairs_within_bounds"] for r in results),
        "gpu_blocks_on_cpu": sum(r["gpu_blocks_on_cpu"] for r in results),
    }
    gpu_pool_mb = round(max((r.get("gpu_pool_bytes", 0) for r in results), default=0) / (1 << 20), 1)
    counts = runs.finish_run(out, qs, run_id, hit_parts, edit_parts, sum_members=False, extra={
        "mode": "search",
        "engine": engine,
        "queries": {"path": str(qs.path.resolve()), "digest": qs.digest},
        "index": {"path": str(index.path.resolve()), "digest": index.digest},
        "chem": qs.manifest["chem"],
        "run_config": run_cfg.to_json(),
        "compared": {"reference_scaffolds": len(qs.keys),
                     "external_scaffolds": index.manifest["counts"]["unique_scaffolds"],
                     "external_rows": index.manifest["counts"]["valid_rows"], **work},
    })
    shutil.rmtree(out / "_parts", ignore_errors=True)
    log("published", out=str(out))
    timings = {"score_s": round(score_s, 3), "write_s": round(time.monotonic() - started - score_s, 3)}
    fresh = not stage["reused"]
    return {"out": str(out), "run_id": run_id, "mode": "search", "engine": engine,
            "engine_requested": requested, "engine_reason": engine_reason, "gpu_devices": devices,
            "gpu_memory_pool_mb": gpu_pool_mb if engine == "gpu" else None, "resumed": resumed,
            "tasks_reused": stage["reused"], "workers": workers,
            "search_threshold": run_cfg.search_threshold.text,
            "edit_rules": list(run_cfg.edit_rules), **work, **counts, "timings": timings,
            "pairs_per_s": round(work["pairs_possible"] / score_s) if fresh and score_s > 0 else None}
