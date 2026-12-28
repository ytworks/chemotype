"""Reading input tables (TSV with header, or Parquet) in resumable chunks.

TSV here means: UTF-8, one record per line, fields separated by a single tab,
no quoting or escaping. Row numbers are 1-based data rows (the header is not
counted). Planning a file reads it once to fix its byte length, SHA-256, row
count and chunk boundaries:

* plain TSV   -> chunks are byte ranges that end on a line boundary
* Parquet     -> chunks are row ranges inside a row group (a large row group is
                 split, so it is processed in parallel like any other input). The
                 parent reads each row group once, in batches of one chunk, and
                 hands the verified values to the workers; no process ever decodes
                 a whole row group, and none decodes the same rows twice
* gzip TSV    -> chunks are row ranges of the decompressed stream; a resumed
                 run has to re-read such a file from its beginning

The plan is the snapshot. Every chunk carries a SHA-256 of its content - the bytes
of a TSV chunk, the decoded values of a Parquet row group - and a worker refuses a
chunk whose content no longer matches *before* it writes anything. So a task is
only ever recorded as finished for verified input, a file that is replaced while it
is being processed cannot leak into the result under the old checksum, and after
the original file is restored the run resumes from verified work only.

Parquet values reach the workers from the parent (like gzip lines), so the plan's
chunk checksums are compared there, before any output exists.

The file checksum and the chunk checksums must describe one and the same version
of the file. Plain TSV is hashed in a single pass. gzip and Parquet need a second
read (decompression, decoding), so the file is hashed before and after it; if the
two differ the file changed during planning and the plan is refused.
After processing, check_snapshot also checks files with no outstanding chunks
and changes outside the planned ranges, including appended rows.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import stat
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import FileSpec
from .errors import ScafError

_BLOCK = 1 << 24
_NEWLINE = 10


def _header_columns(spec: FileSpec, header: list[str], required: list[str]) -> dict:
    """Map logical column names to their position (TSV) or name (Parquet)."""
    resolved = {}
    for logical in required:
        if logical in spec.constants:
            continue
        name = spec.columns.get(logical, logical)
        if name not in header:
            raise ScafError(
                "INPUT_INVALID", f"{spec.name}: column {name!r} (for {logical}) not found",
                hint="Fix the header, or map the column names in catalog.json 'columns'.",
                details={"available_columns": header})
        resolved[logical] = header.index(name) if spec.format == "tsv" else name
    return resolved


def _split_header(line: bytes) -> list[str]:
    text = line.decode("utf-8-sig", "replace").rstrip("\r\n")
    return text.split("\t")


def _plan_tsv_plain(spec: FileSpec, chunk_rows: int, required: list[str]) -> dict:
    h = hashlib.sha256()
    chunks = []
    with open(spec.path, "rb") as f:
        header = f.readline()
        if not header:
            raise ScafError("INPUT_INVALID", f"{spec.name} is empty (a header line is required)")
        h.update(header)
        columns = _header_columns(spec, _split_header(header), required)
        pos = len(header)
        n = 0
        chunk_byte, chunk_row = pos, 0
        chunk_hash = hashlib.sha256()
        last = header[-1:]
        while block := f.read(_BLOCK):
            h.update(block)
            view = memoryview(block)
            newlines = np.flatnonzero(np.frombuffer(block, dtype=np.uint8) == _NEWLINE)
            first = (-(n + 1)) % chunk_rows
            consumed = 0
            for i in range(first, len(newlines), chunk_rows):
                cut = int(newlines[i]) + 1
                chunk_hash.update(view[consumed:cut])
                chunks.append({"start_row": chunk_row, "n_rows": chunk_rows, "byte_start": chunk_byte,
                               "byte_end": pos + cut, "sha256": chunk_hash.hexdigest()})
                chunk_hash = hashlib.sha256()
                consumed = cut
                chunk_byte, chunk_row = pos + cut, chunk_row + chunk_rows
            chunk_hash.update(view[consumed:])
            n += len(newlines)
            pos += len(block)
            last = block[-1:]
        if pos > len(header) and last != b"\n":
            n += 1  # final line without a newline
        if n > chunk_row:
            chunks.append({"start_row": chunk_row, "n_rows": n - chunk_row, "byte_start": chunk_byte,
                           "byte_end": pos, "sha256": chunk_hash.hexdigest()})
    return {"bytes": pos, "sha256": h.hexdigest(), "n_rows": n, "columns": columns,
            "mode": "range", "chunks": chunks}


def _raw_sha256(path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as raw:
        while block := raw.read(_BLOCK):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def _same_version(spec: FileSpec, before: tuple[str, int]) -> None:
    """The file must still be the bytes that were hashed before it was read a second time."""
    try:
        after = _raw_sha256(spec.path)
    except OSError:
        after = None
    if after != before:
        raise ScafError("CHECKSUM_CHANGED", f"{spec.name} changed while it was being planned",
                        hint="Do not modify input files while scaf reads them. Rerun the command.")


def _plan_tsv_gzip(spec: FileSpec, chunk_rows: int, required: list[str]) -> dict:
    before = _raw_sha256(spec.path)
    chunks, n = [], 0
    try:
        with gzip.open(spec.path, "rb") as f:
            header = f.readline()
            if not header:
                raise ScafError("INPUT_INVALID", f"{spec.name} is empty (a header line is required)")
            columns = _header_columns(spec, _split_header(header), required)
            while lines := list(itertools.islice(f, chunk_rows)):
                chunks.append({"start_row": n, "n_rows": len(lines),
                               "sha256": hashlib.sha256(b"".join(lines)).hexdigest()})
                n += len(lines)
    except (OSError, EOFError, zlib.error, ScafError) as exc:
        # Prefer CHECKSUM_CHANGED if a replacement broke the second read.
        _same_version(spec, before)
        if isinstance(exc, ScafError):
            raise
        raise ScafError("INPUT_INVALID", f"{spec.name} is not a readable gzip file: {exc}") from exc
    _same_version(spec, before)
    return {"bytes": before[1], "sha256": before[0], "n_rows": n, "columns": columns,
            "mode": "stream", "chunks": chunks}


def _row_group_strings(table: pa.Table, names: list[str]) -> dict[str, pa.Array]:
    """The needed columns of a row group as string arrays (what scaf actually uses)."""
    out = {}
    for name in names:
        column = table.column(name)
        array = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
        try:
            out[name] = pc.cast(array, pa.large_string())
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as exc:
            raise ScafError("INPUT_INVALID", f"column {name!r} cannot be read as text: {exc}") from exc
    return out


def _strings_digest(arrays: dict[str, pa.Array]) -> str:
    """SHA-256 over the values of the given string arrays (names in sorted order)."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        array = arrays[name]
        n = len(array)
        h.update(name.encode("utf-8") + b"\0" + n.to_bytes(8, "little"))
        if n == 0:
            continue
        h.update(np.packbits(array.is_valid().to_numpy(zero_copy_only=False)).tobytes())
        buffers = array.buffers()
        offsets = np.frombuffer(buffers[1], dtype=np.int64, count=n + 1, offset=array.offset * 8)
        h.update((offsets - offsets[0]).tobytes())
        if buffers[2] is not None:
            h.update(memoryview(buffers[2])[int(offsets[0]):int(offsets[-1])])
    return h.hexdigest()


def _compact(array: pa.Array) -> pa.Array:
    """A copy that owns only its own rows (a slice would carry, and pickle, its parent's buffers)."""
    return pa.concat_arrays([array])


def iter_row_group_chunks(path: str, row_group: int, names: list[str], chunk_rows: int):
    """Decode one row group once, ``chunk_rows`` rows at a time.

    Yields ``(offset, {column: large_string array})`` with exactly ``chunk_rows`` rows
    per chunk except the last. Memory is about one chunk, whatever the row group size.
    """
    names = sorted(set(names))
    pending: list[dict[str, pa.Array]] = []
    have = offset = 0

    def take(rows: int) -> dict[str, pa.Array]:
        nonlocal pending, have
        merged = {name: pa.concat_arrays([part[name] for part in pending]) for name in names}
        out = {name: _compact(array.slice(0, rows)) for name, array in merged.items()}
        rest = {name: array.slice(rows) for name, array in merged.items()}
        have -= rows
        pending = [rest] if have else []
        return out

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=chunk_rows, row_groups=[row_group], columns=names,
                                 use_threads=False):
        pending.append(_row_group_strings(pa.Table.from_batches([batch]), names))
        have += batch.num_rows
        while have >= chunk_rows:
            yield offset, take(chunk_rows)
            offset += chunk_rows
    if have:
        yield offset, take(have)


def _plan_parquet(spec: FileSpec, chunk_rows: int, required: list[str]) -> dict:
    before = _raw_sha256(spec.path)
    try:
        pf = pq.ParquetFile(spec.path)
        columns = _header_columns(spec, list(pf.schema_arrow.names), required)
        names = sorted(set(columns.values()))
        groups = [(rg, pf.metadata.row_group(rg).num_rows) for rg in range(pf.metadata.num_row_groups)]

        def digests(item):
            rg, rows = item
            parts = [(offset, len(next(iter(arrays.values()))), _strings_digest(arrays))
                     for offset, arrays in iter_row_group_chunks(spec.path, rg, names, chunk_rows)]
            if sum(length for _, length, _ in parts) != rows:
                raise _changed(spec.name)
            return parts

        with ThreadPoolExecutor(8) as pool:        # decoding releases the GIL
            per_group = list(pool.map(digests, [g for g in groups if g[1]]))
    except ScafError:
        raise
    except Exception as exc:
        raise ScafError("INPUT_INVALID", f"{spec.name} is not a readable Parquet file: {exc}") from exc
    chunks, start = [], 0
    parts_of = dict(zip([rg for rg, rows in groups if rows], per_group))
    for rg, rows in groups:
        for offset, length, digest in parts_of.get(rg, []):
            chunks.append({"start_row": start + offset, "n_rows": length, "row_group": rg,
                           "row_offset": offset, "sha256": digest})
        start += rows
    _same_version(spec, before)
    return {"bytes": before[1], "sha256": before[0], "n_rows": start, "columns": columns,
            "mode": "parquet", "chunks": chunks}


def _stamp(info) -> tuple[int, int, int, int]:
    """A hint to rehash, never part of snapshot identity or resume state."""
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def plan_inputs(specs: list[FileSpec], chunk_rows: int, required: list[str]) -> dict:
    """Fix the snapshot of all inputs. Order of ``specs`` defines row ids.

    Returns ``{"files": [...], "chunks": [...], "n_rows": N}`` where every chunk
    has a global ``chunk_id`` and the global ``row_start`` of its first row.
    """
    files, chunks = [], []
    row_start = 0
    for index, spec in enumerate(specs):
        try:
            info = Path(spec.path).stat()
        except FileNotFoundError:
            info = None
        if info is None or not stat.S_ISREG(info.st_mode):
            raise ScafError("NOT_FOUND", f"input file {spec.name} does not exist ({spec.path})")
        if spec.format == "parquet":
            plan = _plan_parquet(spec, chunk_rows, required)
        elif spec.compression == "gzip":
            plan = _plan_tsv_gzip(spec, chunk_rows, required)
        else:
            plan = _plan_tsv_plain(spec, chunk_rows, required)
        first_chunk = len(chunks)
        for chunk in plan.pop("chunks"):
            chunk.update(chunk_id=len(chunks), file=index, row_start=row_start + chunk["start_row"])
            chunks.append(chunk)
        plan["column_names"] = {logical: spec.columns.get(logical, logical)
                                for logical in required if logical not in spec.constants}
        files.append({"path": spec.name, "abs_path": spec.path, "stamp": _stamp(info), "format": spec.format,
                      "compression": spec.compression, "constants": spec.constants,
                      "row_start": row_start, "first_chunk": first_chunk,
                      "n_chunks": len(chunks) - first_chunk, **plan})
        row_start += plan["n_rows"]
    return {"files": files, "chunks": chunks, "n_rows": row_start}


def input_identity(plan: dict) -> list[dict]:
    """The part of a plan that identifies the snapshot (goes into manifests)."""
    return [{"path": f["path"], "format": f["format"], "compression": f["compression"],
             "bytes": f["bytes"], "sha256": f["sha256"], "n_rows": f["n_rows"],
             "row_start": f["row_start"], "columns": f["column_names"], "constants": f["constants"]}
            for f in plan["files"]]


def definition_digest_fields(plan: dict) -> list[dict]:
    """What decides the stored rows: file contents, how columns are mapped, constants."""
    return [{"path": f["path"], "sha256": f["sha256"], "format": f["format"],
             "compression": f["compression"], "columns": f["column_names"], "constants": f["constants"]}
            for f in plan["files"]]


def _changed(name: str) -> ScafError:
    return ScafError("CHECKSUM_CHANGED", f"{name} changed while it was being processed",
                     hint="Nothing from the changed file was kept. Restore the file and rerun the same "
                          "command to resume, or rerun with --force to start from the new content.")


def check_snapshot(plan: dict) -> None:
    """Recheck every input after the workers finish, including fully reused files.

    The chunk hashes cover the rows read, but cannot detect an append or a
    replacement after the last read. Avoid another full pass on unchanged files.
    """
    for file in plan["files"]:
        path = Path(file["abs_path"])
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != file["bytes"]:
                raise _changed(file["path"])
            if _stamp(info) != file["stamp"]:
                if _raw_sha256(path) != (file["sha256"], file["bytes"]) or _stamp(path.stat()) != _stamp(info):
                    raise _changed(file["path"])
        except OSError:
            raise _changed(file["path"]) from None


def iter_payloads(plan: dict, skip: set[int] = frozenset()):
    """Yield one self-contained work item per chunk that is not in ``skip``.

    Range (plain TSV) chunks only carry coordinates; the worker reads the bytes.
    Stream (gzip) chunks carry their decompressed lines, Parquet chunks their
    values: the file is read here once, front to back, one chunk at a time.
    """
    for file in plan["files"]:
        chunks = plan["chunks"][file["first_chunk"]:file["first_chunk"] + file["n_chunks"]]
        todo = [c for c in chunks if c["chunk_id"] not in skip]
        if not todo:
            continue
        base = {"path": file["abs_path"], "name": file["path"], "mode": file["mode"],
                "columns": file["columns"], "constants": file["constants"]}
        if file["mode"] == "range":
            for chunk in todo:
                yield {**base, **chunk}
            continue
        if file["mode"] == "parquet":
            names = sorted(set(file["columns"].values()))
            by_group: dict[int, list[dict]] = {}
            for chunk in chunks:
                by_group.setdefault(chunk["row_group"], []).append(chunk)
            for rg, group_chunks in by_group.items():
                if all(c["chunk_id"] in skip for c in group_chunks):
                    continue                          # resume: a finished row group is not decoded
                pieces = iter_row_group_chunks(file["abs_path"], rg, names,
                                               max(c["n_rows"] for c in group_chunks))

                def next_piece():
                    try:
                        return next(pieces)
                    except StopIteration:
                        return None
                    except ScafError:
                        raise
                    except Exception:
                        raise _changed(file["path"]) from None

                for chunk in group_chunks:            # one chunk in memory at a time
                    piece = next_piece()
                    if piece is None or piece[0] != chunk["row_offset"] or \
                            len(next(iter(piece[1].values()))) != chunk["n_rows"]:
                        raise _changed(file["path"])
                    if chunk["chunk_id"] not in skip:
                        yield {**base, **chunk, "arrays": piece[1]}
                if next_piece() is not None:
                    raise _changed(file["path"])
            continue
        try:
            with gzip.open(file["abs_path"], "rb") as f:
                f.readline()
                for chunk in chunks:
                    lines = list(itertools.islice(f, chunk["n_rows"]))
                    if len(lines) != chunk["n_rows"]:
                        raise _changed(file["path"])
                    if chunk["chunk_id"] not in skip:
                        yield {**base, **chunk, "data": b"".join(lines)}
                if f.read(1):  # Also force validation of the gzip trailer at EOF.
                    raise _changed(file["path"])
        except (OSError, EOFError, zlib.error):
            raise _changed(file["path"]) from None


def _decode(value: bytes | None) -> str | None:
    return None if value is None else value.decode("utf-8", "replace")


def read_payload(payload: dict, logical: list[str]) -> dict[str, list]:
    """Materialize one chunk as ``{logical column: list of str-or-None}``."""
    n = payload["n_rows"]
    out: dict[str, list] = {}
    for name, value in payload["constants"].items():
        if name in logical:
            out[name] = [value] * n
    wanted = [name for name in logical if name not in out]
    if payload["mode"] == "parquet":
        # Every mapped column takes part in the checksum, whatever subset is wanted here.
        arrays = payload["arrays"]
        if _strings_digest(arrays) != payload["sha256"] or any(len(a) != n for a in arrays.values()):
            raise _changed(payload["name"])      # not the values the plan (and the manifest) describe
        for name in wanted:
            out[name] = arrays[payload["columns"][name]].to_pylist()
        return out
    if payload["mode"] == "range":
        try:
            with open(payload["path"], "rb") as f:
                f.seek(payload["byte_start"])
                data = f.read(payload["byte_end"] - payload["byte_start"])
        except OSError:
            raise _changed(payload["name"]) from None
    else:
        data = payload["data"]
    if hashlib.sha256(data).hexdigest() != payload["sha256"]:
        raise _changed(payload["name"])      # not the bytes the plan (and the manifest) describe
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    if len(lines) != n:
        raise _changed(payload["name"])
    positions = [payload["columns"][name] for name in wanted]
    columns: list[list] = [[] for _ in wanted]
    for line in lines:
        parts = line.rstrip(b"\r").split(b"\t")
        for column, pos in zip(columns, positions):
            column.append(_decode(parts[pos]) if pos < len(parts) else None)
    for name, column in zip(wanted, columns):
        out[name] = column
    return out


def read_all(spec: FileSpec, logical: list[str]) -> tuple[dict, dict[str, list]]:
    """Plan and read a small table completely (used for the seed list)."""
    plan = plan_inputs([spec], 1 << 62, logical)
    out: dict[str, list] = {name: [] for name in logical}
    for payload in iter_payloads(plan):
        part = read_payload(payload, logical)
        for name in logical:
            out[name].extend(part[name])
    check_snapshot(plan)
    return plan, out


MAX_CHUNK_ROWS = 200_000
MIN_CHUNK_ROWS = 5_000


def estimate_rows(specs: list[FileSpec]) -> int:
    """Cheap row estimate (exact for Parquet, sampled for TSV). Only used for sizing."""
    total = 0
    for spec in specs:
        path = Path(spec.path)
        if not path.is_file():
            continue
        try:
            if spec.format == "parquet":
                total += pq.ParquetFile(spec.path).metadata.num_rows
                continue
            opener = gzip.open if spec.compression == "gzip" else open
            with opener(spec.path, "rb") as f:
                sample = f.read(1 << 20)
            lines = max(1, sample.count(b"\n"))
            size = path.stat().st_size * (5 if spec.compression == "gzip" else 1)
            total += int(size / (len(sample) / lines)) if sample else 0
        except Exception:
            continue
    return total


def auto_chunk_rows(specs: list[FileSpec], workers: int) -> int:
    """Rows per chunk so that every worker gets several chunks, within fixed bounds."""
    return max(MIN_CHUNK_ROWS, min(MAX_CHUNK_ROWS, estimate_rows(specs) // (max(1, workers) * 4)))


def resolve_chunk_rows(chunk_rows: int | None, specs: list[FileSpec], workers: int, out, command: str) -> int:
    """Explicit value, else the value of an interrupted run in ``out``, else automatic."""
    if chunk_rows is not None:
        return chunk_rows
    state = Path(out) / "_state.json"
    if state.exists() and not (Path(out) / "manifest.json").exists():
        try:
            import json
            previous = json.loads(state.read_text(encoding="utf-8"))
            if (isinstance(previous, dict) and previous.get("tool") == "scaf" and previous.get("command") == command
                    and type(previous.get("chunk_rows")) is int and previous["chunk_rows"] > 0):
                return previous["chunk_rows"]
        except (OSError, ValueError):
            pass
    return auto_chunk_rows(specs, workers)
