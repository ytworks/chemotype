"""`scaf export`: counts per group, hit scaffolds, or every matching external row.

Compound export streams the result in its final order
(group_id, kind, target_key, row_id) through bounded windows, so the size of a
group never has to fit in memory, and there is no implicit cap on the number
of rows written.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from . import manifest, runs
from .errors import ScafError
from .index import READ_THREADS, Index

EXPORT_MANIFEST = "export.json"
WINDOW_ROWS = 2_000_000

COMPOUND_SCHEMA = pa.schema([
    ("group_id", pa.string()), ("row_id", pa.uint64()), ("source_id", pa.string()),
    ("vendor_id", pa.string()), ("original_smiles", pa.string()), ("kind", pa.string()),
    ("target_key", pa.string()), ("reasons", pa.uint8()), ("reason_names", pa.string()),
    ("score_num", pa.uint32()), ("score_den", pa.uint32()), ("best_reference_key", pa.string()),
])
_HIT_COLUMNS = ["kind", "target_key", "reasons", "reason_names", "score_num", "score_den",
                "best_reference_key"]


class _Sink:
    """Appends tables to one output file (Parquet or TSV), published on close."""

    def __init__(self, path: Path, fmt: str, schema: pa.Schema):
        self.path, self.fmt, self.schema = path, fmt, schema
        self.tmp = path.with_name(f".{path.name}.tmp")
        self.rows = 0
        if fmt == "parquet":
            self._writer = pq.ParquetWriter(self.tmp, schema, compression="zstd", version="2.6")
        else:
            self._file = open(self.tmp, "wb")
            self._file.write(("\t".join(schema.names) + "\n").encode("utf-8"))

    def write(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        table = table.cast(self.schema)
        if self.fmt == "parquet":
            self._writer.write_table(table)
        else:
            options = pacsv.WriteOptions(include_header=False, delimiter="\t", quoting_style="none")
            try:
                pacsv.write_csv(table, self._file, options)
            except pa.ArrowInvalid as exc:
                raise ScafError("INPUT_INVALID", f"a value cannot be written as TSV: {exc}",
                                hint="Export with --format parquet instead.") from exc
        self.rows += table.num_rows

    def close(self) -> None:
        if self.fmt == "parquet":
            self._writer.close()
        else:
            self._file.close()
        os.replace(self.tmp, self.path)


def _write_single(table: pa.Table, path: Path, fmt: str) -> None:
    sink = _Sink(path, fmt, table.schema)
    sink.write(table)
    sink.close()


def _prepare_out(out, force: bool) -> Path:
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise ScafError("OUTPUT_EXISTS", f"{out} exists and is not a directory",
                        hint="--out is a directory; the files are created inside it.")
    if out.is_dir() and any(out.iterdir()):
        previous = out / EXPORT_MANIFEST
        if not force:
            raise ScafError("OUTPUT_EXISTS", f"{out} already exists and is not empty",
                            hint="Pass --force to replace a previous export, or choose another --out.")
        if not previous.exists():
            raise ScafError("OUTPUT_EXISTS", f"{out} is not empty and is not a previous scaf export",
                            hint="Choose a new or empty --out directory.")
        for entry in manifest.read_json(previous).get("files", []):
            target = out / Path(entry["file"]).name
            if target.exists():
                target.unlink()
        previous.unlink()
    out.mkdir(parents=True, exist_ok=True)
    return out


def _windows(member_counts: list[int], budget: int):
    """Split consecutive hits into slices holding about ``budget`` rows.

    Yields lists of (hit position, member start, member stop). A hit larger
    than the budget is cut into several pieces across windows.
    """
    window, size = [], 0
    for pos, count in enumerate(member_counts):
        start = 0
        while start < count:
            take = min(count - start, budget - size)
            window.append((pos, start, start + take))
            size += take
            start += take
            if size >= budget:
                yield window
                window, size = [], 0
    if window:
        yield window


def _index_rows(index: Index, hits: dict, window: list) -> pa.Table:
    """Catalog rows of one window, in output order, with a ``_hit`` column.

    Shards are opened one at a time: a window can touch all 256 of them, and
    keeping every mapping open would exhaust file descriptors.
    """
    pieces: list = [None] * len(window)
    by_shard: dict[int, list[int]] = {}
    for w, (pos, _, _) in enumerate(window):
        by_shard.setdefault(hits["shard_id"][pos], []).append(w)
    for shard_id in sorted(by_shard):
        shard = index.open_shard(shard_id)
        for w in by_shard[shard_id]:
            pos, start, stop = window[w]
            members = shard.members_of(hits["local_id"][pos])
            if len(members) != hits["member_count"][pos]:
                raise ScafError("INDEX_CORRUPT",
                                f"scaffold {hits['target_key'][pos]!r} has {len(members)} members in the "
                                f"index but the run recorded {hits['member_count'][pos]}",
                                hint="The index is not the one this run searched.")
            pieces[w] = np.array(members[start:stop], dtype=np.int64)
        del shard
    ids = np.concatenate(pieces)
    hit_pos = np.concatenate([np.full(len(piece), window[w][0], dtype=np.int64)
                              for w, piece in enumerate(pieces)])
    order = np.argsort(ids, kind="stable")
    rows = index.catalog_rows(ids[order])
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    return rows.take(pa.array(inverse)).append_column("_hit", pa.array(hit_pos))


def _scan_rows(run: Path, hits: dict, window: list) -> pa.Table:
    """Hit rows of one window of a scan run, in output order, with a ``_hit`` column."""
    wanted: dict[tuple[str, str], list[int]] = {}
    for pos, _, _ in window:
        wanted.setdefault((hits["kind"][pos], hits["target_key"][pos]), []).append(pos)
    by_kind: dict[str, list[str]] = {}
    for kind, key in wanted:
        by_kind.setdefault(kind, []).append(key)
    value_sets = {kind: pa.array(key_list, pa.string()) for kind, key_list in by_kind.items()}

    def read(path) -> pa.Table:
        table = pq.read_table(path, use_threads=False)
        mask = None
        for kind, value_set in value_sets.items():
            m = pc.and_(pc.equal(table["kind"], kind), pc.is_in(table["target_key"], value_set=value_set))
            mask = m if mask is None else pc.or_(mask, m)
        return table.filter(mask)

    files = sorted((run / "hit_rows").glob("chunk-*.parquet"))
    with ThreadPoolExecutor(READ_THREADS) as pool:
        parts = [table for table in pool.map(read, files) if table.num_rows]
    if not parts:
        raise ScafError("INDEX_CORRUPT", f"{run / 'hit_rows'} holds no rows for the recorded hits")
    rows = pa.concat_tables(parts).combine_chunks()
    rows = rows.take(pc.sort_indices(rows, sort_keys=[("kind", "ascending"), ("target_key", "ascending"),
                                                      ("row_id", "ascending")]))
    kinds, key_col = rows["kind"].to_pylist(), rows["target_key"].to_pylist()
    spans: dict[tuple[str, str], tuple[int, int]] = {}
    start = 0
    for i in range(1, len(kinds) + 1):
        if i == len(kinds) or (kinds[i], key_col[i]) != (kinds[start], key_col[start]):
            spans[(kinds[start], key_col[start])] = (start, i)
            start = i
    take, hit_pos = [], []
    for pos, first, last in window:
        s, e = spans.get((hits["kind"][pos], hits["target_key"][pos]), (0, 0))
        if e - s != hits["member_count"][pos]:
            raise ScafError("INDEX_CORRUPT",
                            f"scaffold {hits['target_key'][pos]!r} has {e - s} hit rows but the run "
                            f"recorded {hits['member_count'][pos]}")
        take.append(np.arange(s + first, s + last, dtype=np.int64))
        hit_pos.append(np.full(last - first, pos, dtype=np.int64))
    rows = rows.select(["row_id", "source_id", "vendor_id", "original_smiles"])
    return rows.take(pa.array(np.concatenate(take))).append_column("_hit", pa.array(np.concatenate(hit_pos)))


def _export_compounds(run: Path, mf: dict, hits_table: pa.Table, group_ids: list[str], counts: dict,
                      out: Path, fmt: str, index_path, part_rows: int, log) -> list[dict]:
    hits = {name: hits_table[name].to_pylist() for name in hits_table.column_names}
    mode = mf["mode"]
    index = None
    if mode == "search":
        index = Index(index_path or mf["index"]["path"])
        if index.digest != mf["index"]["digest"]:
            raise ScafError("CONFIG_MISMATCH", f"{index.path} is not the index this run searched",
                            hint="Pass the original index with --index.",
                            details={"run_index_digest": mf["index"]["digest"], "index_digest": index.digest})
    files: list[dict] = []
    state = {"sink": None, "group": None, "part": 0, "group_rows": 0}

    def open_sink(group_id: str) -> None:
        split = counts[group_id] > part_rows
        name = f"{group_id}.part-{state['part']:05d}.{fmt}" if split else f"{group_id}.{fmt}"
        state["sink"] = _Sink(out / name, fmt, COMPOUND_SCHEMA)
        files.append({"file": name, "group_id": group_id, "rows": 0})

    def close_sink() -> None:
        if state["sink"] is not None:
            state["sink"].close()
            files[-1]["rows"] = state["sink"].rows
            state["sink"] = None

    def emit(group_id: str, table: pa.Table) -> None:
        if group_id != state["group"]:
            close_sink()
            state.update(group=group_id, part=0, group_rows=0)
            open_sink(group_id)
        offset = 0
        while offset < table.num_rows:
            room = part_rows - state["sink"].rows
            if room == 0:
                close_sink()
                state["part"] += 1
                open_sink(group_id)
                room = part_rows
            piece = table.slice(offset, room)
            state["sink"].write(piece)
            offset += piece.num_rows

    # hits_table is already restricted to the requested groups and ordered for output.
    sub = hits
    meta = hits_table.select(["group_id", *_HIT_COLUMNS])
    names_of_group, group_code = np.unique(np.array(sub["group_id"], dtype=object), return_inverse=True) \
        if hits_table.num_rows else (np.array([], dtype=object), np.zeros(0, dtype=np.int64))
    done_rows = 0
    total = sum(sub["member_count"])
    for window in _windows(sub["member_count"], WINDOW_ROWS):
        rows = _index_rows(index, sub, window) if mode == "search" else _scan_rows(run, sub, window)
        hit_pos = rows["_hit"].to_numpy()
        taken = meta.take(pa.array(hit_pos))
        columns = {"group_id": taken["group_id"], "row_id": rows["row_id"], "source_id": rows["source_id"],
                   "vendor_id": rows["vendor_id"], "original_smiles": rows["original_smiles"]}
        for name in _HIT_COLUMNS:
            columns[name] = taken[name]
        table = pa.table(columns).cast(COMPOUND_SCHEMA).combine_chunks()
        codes = group_code[hit_pos]
        edges = np.concatenate(([0], np.flatnonzero(np.diff(codes)) + 1, [len(codes)]))
        for start, stop in zip(edges[:-1], edges[1:]):
            emit(str(names_of_group[codes[start]]), table.slice(int(start), int(stop - start)))
        done_rows += table.num_rows
        log("export_progress", rows=done_rows, total_rows=total)
    close_sink()
    # Groups without hits still get an (empty) file so every requested group has an output.
    have = {f["group_id"] for f in files}
    for group_id in group_ids:
        if group_id not in have:
            name = f"{group_id}.{fmt}"
            _write_single(COMPOUND_SCHEMA.empty_table(), out / name, fmt)
            files.append({"file": name, "group_id": group_id, "rows": 0})
    files.sort(key=lambda f: f["file"])
    return files


def run_export(run_path, level: str, out, group: str | None = None, fmt: str = "parquet",
               index=None, part_rows: int = 5_000_000, force: bool = False,
               log=lambda *a, **k: None) -> dict:
    run = Path(run_path)
    mf = manifest.load_manifest(run, "run")
    try:
        hits = pq.read_table(run / runs.GROUP_HITS)
        counts_table = pq.read_table(run / runs.GROUP_COUNTS)
    except Exception as exc:
        raise ScafError("INDEX_CORRUPT", f"run tables in {run} are unreadable: {exc}") from exc
    all_groups = counts_table["group_id"].to_pylist()
    if group is not None and group not in all_groups:
        raise ScafError("NOT_FOUND", f"group {group!r} does not exist in this run",
                        hint="Group ids look like G0001; list them with `scaf export --level groups`.",
                        details={"first_groups": all_groups[:10], "groups": len(all_groups)})
    group_ids = [group] if group is not None else all_groups
    out = _prepare_out(out, force)
    started = time.monotonic()   # counts are fixed at this point; from here on it is expansion

    if group is not None:
        counts_table = counts_table.filter(pc.equal(counts_table["group_id"], group))
        hits = hits.filter(pc.equal(hits["group_id"], group))
    scaffold_counts = dict(zip(counts_table["group_id"].to_pylist(), counts_table["scaffold_count"].to_pylist()))
    compound_counts = dict(zip(counts_table["group_id"].to_pylist(), counts_table["compound_count"].to_pylist()))
    result: dict = {"run_id": mf["run_id"], "level": level, "format": fmt, "out": str(out),
                    "groups": len(group_ids),
                    "scaffold_rows": sum(scaffold_counts.values()),
                    "compound_rows": sum(compound_counts.values())}
    if level == "groups":
        name = f"groups.{fmt}"
        _write_single(counts_table, out / name, fmt)
        files = [{"file": name, "rows": counts_table.num_rows}]
        result["group_counts"] = [
            {"group_id": g, "scaffold_count": scaffold_counts[g], "compound_count": compound_counts[g]}
            for g in group_ids]
    elif level == "scaffolds":
        name = f"scaffolds.{fmt}"
        _write_single(hits, out / name, fmt)
        files = [{"file": name, "rows": hits.num_rows}]
    else:
        files = _export_compounds(run, mf, hits, group_ids, compound_counts, out, fmt, index, part_rows, log)
        written = sum(f["rows"] for f in files)
        if written != result["compound_rows"]:
            raise ScafError("INTERNAL", f"wrote {written} rows, expected {result['compound_rows']}")
    result["files"] = files
    result["rows_written"] = sum(f["rows"] for f in files)
    result["bytes_written"] = sum((out / f["file"]).stat().st_size for f in files)
    manifest.write_json_atomic(out / EXPORT_MANIFEST, {"artifact": "export", **{k: v for k, v in result.items()
                                                                              if k != "group_counts"}})
    seconds = time.monotonic() - started
    result["write_s"] = round(seconds, 3)
    result["rows_per_s"] = round(result["rows_written"] / seconds) if seconds > 0 else None
    result["bytes_per_s"] = round(result["bytes_written"] / seconds) if seconds > 0 else None
    return result
