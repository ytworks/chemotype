"""`scaf export`: counts per group, hit scaffolds, or every matching external row.

Compound export streams the result in its final order
(group_id, kind, target_key, row_id) through bounded windows, so the size of a
group never has to fit in memory, and there is no implicit cap on the number
of rows written.
"""

from __future__ import annotations

import os
import re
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
from .index_build import chunk_name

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


_EXPORT_FILE = re.compile(r"^(groups|scaffolds|G\d+(\.part-\d{5})?)\.(parquet|tsv)$")


def _prepare_out(out, force: bool) -> Path:
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise ScafError("OUTPUT_EXISTS", f"{out} exists and is not a directory",
                        hint="--out is a directory; the files are created inside it.")
    if out.is_dir() and any(out.iterdir()):
        if not force:
            raise ScafError("OUTPUT_EXISTS", f"{out} already exists and is not empty",
                            hint="Pass --force to replace a previous export, or choose another --out.")
        previous = out / EXPORT_MANIFEST
        try:
            record = manifest.read_json(previous) if previous.exists() else None
        except (OSError, ValueError):
            record = None
        if not isinstance(record, dict) or record.get("tool") != manifest.TOOL \
                or record.get("artifact") != "export":
            raise ScafError("OUTPUT_EXISTS", f"{out} is not empty and is not a previous scaf export",
                            hint="Choose a new or empty --out directory.")
        # Only files this export wrote: listed in its own record and named like export files.
        listed = {str(entry.get("file")) for entry in record.get("files", []) if isinstance(entry, dict)}
        mine = {name for name in listed if _EXPORT_FILE.match(name)} | {EXPORT_MANIFEST}
        foreign = sorted(e.name for e in out.iterdir() if e.name not in mine)
        if foreign:
            raise ScafError("OUTPUT_EXISTS",
                            f"{out} holds {len(foreign)} entr{'y' if len(foreign) == 1 else 'ies'} the "
                            "previous export did not create; refusing to replace it",
                            hint="Move those files away, or choose another --out.",
                            details={"foreign_entries": foreign[:20]})
        for name in mine:
            target = out / name
            if target.is_file():
                target.unlink()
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
        by_shard.setdefault(int(hits["shard_id"][pos]), []).append(w)
    for shard_id in sorted(by_shard):
        shard = index.open_shard(shard_id)
        for w in by_shard[shard_id]:
            pos, start, stop = window[w]
            members = shard.members_of(int(hits["local_id"][pos]))
            if len(members) != hits["member_count"][pos]:
                key = hits["keys"]["target_key"][pos].as_py()
                raise ScafError("INDEX_CORRUPT",
                                f"scaffold {key!r} has {len(members)} members in the "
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


FEW_SCAFFOLDS = 64      # up to this many whole scaffolds in a window, read only the chunks that hold them


def _scan_rows(run: Path, hit_index: runs.HitIndex, hits: dict, window: list, chunk_ids: list[int]) -> pa.Table:
    """Hit rows of one window of a scan run, in output order, with a ``_hit`` column.

    The rows of a scaffold lie in the ``hit_rows`` chunk files in ascending row
    order, and the run's hit index says how many each chunk holds. A window is a
    list of pieces (hit, first row, last row):

    * a piece that is a *part* of a scaffold (a frequent scaffold cut across
      windows) maps to a few chunks and a row range in each, and only those rows
      are kept - a scaffold with a hundred million rows is never loaded whole;
    * pieces that are whole scaffolds are fetched together: each chunk is filtered
      once for all of their keys.

    Everything per row is done on arrays; Python only loops over pieces and chunks.
    """
    n_pieces = len(window)
    positions = np.array([pos for pos, _, _ in window], dtype=np.int64)
    taken = hits["keys"].take(pa.array(positions))
    piece_keys = taken["target_key"].to_pylist()          # a key string determines its kind
    piece_kinds = taken["kind"].to_pylist()
    want_rows = np.array([last - first for _, first, last in window], dtype=np.int64)

    whole = [w for w, (pos, first, last) in enumerate(window)
             if first == 0 and last == int(hits["member_count"][pos])]
    whole_set = set(whole)
    # key -> the pieces that want all of its rows (several when groups share the scaffold)
    pieces_of_key: dict[str, list[int]] = {}
    for w in whole:
        pieces_of_key.setdefault(piece_keys[w], []).append(w)
    unique_keys = sorted(pieces_of_key)
    key_array = pa.array(unique_keys, pa.string())
    flat = np.array([w for key in unique_keys for w in pieces_of_key[key]], dtype=np.int64)
    per_key = np.array([len(pieces_of_key[key]) for key in unique_keys], dtype=np.int64)
    key_start = np.concatenate(([0], np.cumsum(per_key)))[:-1] if unique_keys else np.zeros(0, dtype=np.int64)

    # chunk id -> [(piece, key, first row in chunk, last row in chunk)] for partial pieces
    ranges: dict[int, list] = {}
    for w, (pos, first, last) in enumerate(window):
        if w in whole_set:
            continue
        chunks, counts = hit_index.chunks_of(piece_kinds[w], piece_keys[w])
        ends = np.cumsum(counts)
        if not len(ends) or int(ends[-1]) != int(hits["member_count"][pos]):
            raise ScafError("INDEX_CORRUPT", f"scaffold {piece_keys[w]!r}: the hit index counts "
                                             f"{int(ends[-1]) if len(ends) else 0} rows, the run recorded "
                                             f"{int(hits['member_count'][pos])}")
        k = int(np.searchsorted(ends, first, "right"))
        while k < len(ends) and int(ends[k]) - int(counts[k]) < last:
            begin = int(ends[k]) - int(counts[k])
            ranges.setdefault(int(chunks[k]), []).append(
                (w, piece_keys[w], max(first, begin) - begin, min(last, int(ends[k])) - begin))
            k += 1

    if len(unique_keys) > FEW_SCAFFOLDS:
        whole_chunks = set(chunk_ids)                     # many small scaffolds: they are everywhere
    else:
        whole_chunks = set()
        for key in unique_keys:
            w = pieces_of_key[key][0]
            whole_chunks.update(int(c) for c in hit_index.chunks_of(piece_kinds[w], key)[0])

    columns = ["row_id", "source_id", "vendor_id", "original_smiles"]

    def read(chunk_id: int):
        path = run / "hit_rows" / f"{chunk_name(chunk_id)}.parquet"
        if not path.exists():
            return None
        try:
            table = pq.read_table(path, use_threads=False)
        except Exception as exc:
            raise ScafError("INDEX_CORRUPT", f"{path} is unreadable: {exc}") from exc
        parts, piece_parts = [], []
        if chunk_id in whole_chunks and unique_keys:
            which = pc.index_in(table["target_key"], value_set=key_array).combine_chunks()
            rows = np.flatnonzero(which.is_valid().to_numpy(zero_copy_only=False))
            if len(rows):
                key_no = which.to_numpy(zero_copy_only=False)[rows].astype(np.int64)
                copies = per_key[key_no]                   # a row goes to every piece of its key
                row_rep = np.repeat(rows, copies)
                within = np.arange(len(row_rep)) - np.repeat(np.cumsum(copies) - copies, copies)
                parts.append(row_rep)
                piece_parts.append(flat[np.repeat(key_start[key_no], copies) + within])
        for w, key, lo, hi in ranges.get(chunk_id, ()):
            rows = np.flatnonzero(pc.equal(table["target_key"], key).to_numpy(zero_copy_only=False))
            if hi > len(rows):
                raise ScafError("INDEX_CORRUPT", f"{path} holds {len(rows)} rows of scaffold {key!r}, "
                                                 f"the hit index expects at least {hi}")
            parts.append(rows[lo:hi])                      # rows of a chunk file are in row_id order
            piece_parts.append(np.full(hi - lo, w, dtype=np.int64))
        if not parts:
            return None
        rows, piece = np.concatenate(parts), np.concatenate(piece_parts)
        return table.select(columns).take(pa.array(rows)), piece

    needed = sorted(whole_chunks | set(ranges))
    tables, piece_ids = [], []
    with ThreadPoolExecutor(READ_THREADS) as pool:
        for result in pool.map(read, needed):              # chunk order is row order
            if result is not None:
                tables.append(result[0])
                piece_ids.append(result[1])
    piece = np.concatenate(piece_ids) if piece_ids else np.zeros(0, dtype=np.int64)
    got_rows = np.bincount(piece, minlength=n_pieces)
    if (got_rows != want_rows).any():
        w = int(np.flatnonzero(got_rows != want_rows)[0])
        raise ScafError("INDEX_CORRUPT", f"scaffold {piece_keys[w]!r}: read {int(got_rows[w])} hit rows, "
                                         f"expected {int(want_rows[w])}")
    # Within a chunk rows are ascending and chunks were visited in order, so a stable sort
    # by piece leaves every piece in row_id order.
    row_ids = pa.concat_tables(tables)["row_id"].to_numpy() if tables else np.zeros(0, dtype=np.uint64)
    order = np.lexsort((row_ids, piece))
    return pa.concat_tables(tables).take(pa.array(order)).append_column("_hit", pa.array(positions[piece[order]]))


def _export_compounds(run: Path, mf: dict, hits_table: pa.Table, group_ids: list[str], counts: dict,
                      out: Path, fmt: str, index_path, part_rows: int, log) -> list[dict]:
    # Per-hit data stays in Arrow/NumPy: a run can hold tens of millions of hits.
    hits_table = hits_table.combine_chunks()
    member_count = hits_table["member_count"].to_numpy().astype(np.int64) if hits_table.num_rows \
        else np.zeros(0, dtype=np.int64)
    hits = {"member_count": member_count, "keys": hits_table.select(["kind", "target_key"])}
    mode = mf["mode"]
    index = hit_index = None
    scan_chunks: list[int] = []
    if mode == "scan":
        hit_index = runs.HitIndex(run)
        scan_chunks = [c["chunk_id"] for c in mf.get("chunks", []) if "hit_rows" in c.get("files", {})]
    else:
        hits["shard_id"] = hits_table["shard_id"].to_numpy(zero_copy_only=False)
        hits["local_id"] = hits_table["local_id"].to_numpy(zero_copy_only=False)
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
    if hits_table.num_rows:
        encoded = hits_table["group_id"].chunk(0).dictionary_encode()
        names_of_group, group_code = encoded.dictionary.to_pylist(), encoded.indices.to_numpy()
    else:
        names_of_group, group_code = [], np.zeros(0, dtype=np.int64)
    done_rows = 0
    total = int(member_count.sum())
    for window in _windows(member_count.tolist(), WINDOW_ROWS):
        rows = _index_rows(index, sub, window) if mode == "search" \
            else _scan_rows(run, hit_index, sub, window, scan_chunks)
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
        counts_table = pq.read_table(run / runs.GROUP_COUNTS)
    except Exception as exc:
        raise ScafError("INDEX_CORRUPT", f"run tables in {run} are unreadable: {exc}") from exc

    def read_hits() -> pa.Table:
        """Only for --level scaffolds/compounds: counts never cost in proportion to the hits."""
        try:
            return pq.read_table(run / runs.GROUP_HITS,
                                 filters=[("group_id", "==", group)] if group is not None else None)
        except Exception as exc:
            raise ScafError("INDEX_CORRUPT", f"{run / runs.GROUP_HITS} is unreadable: {exc}") from exc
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
        hits = read_hits()
        _write_single(hits, out / name, fmt)
        files = [{"file": name, "rows": hits.num_rows}]
    else:
        files = _export_compounds(run, mf, read_hits(), group_ids, compound_counts, out, fmt, index,
                                  part_rows, log)
        written = sum(f["rows"] for f in files)
        if written != result["compound_rows"]:
            raise ScafError("INTERNAL", f"wrote {written} rows, expected {result['compound_rows']}")
    result["files"] = files
    result["rows_written"] = sum(f["rows"] for f in files)
    result["bytes_written"] = sum((out / f["file"]).stat().st_size for f in files)
    manifest.write_json_atomic(out / EXPORT_MANIFEST, {"tool": manifest.TOOL, "artifact": "export",
                                                       **{k: v for k, v in result.items()
                                                                              if k != "group_counts"}})
    seconds = time.monotonic() - started
    result["write_s"] = round(seconds, 3)
    result["rows_per_s"] = round(result["rows_written"] / seconds) if seconds > 0 else None
    result["bytes_per_s"] = round(result["bytes_written"] / seconds) if seconds > 0 else None
    return result
