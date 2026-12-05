"""Reading input tables (TSV with header, or Parquet) in resumable chunks.

TSV here means: UTF-8, one record per line, fields separated by a single tab,
no quoting or escaping. Row numbers are 1-based data rows (the header is not
counted). Planning a file reads it once to fix its byte length, SHA-256, row
count and chunk boundaries:

* plain TSV   -> chunks are byte ranges that end on a line boundary
* Parquet     -> chunks are row groups
* gzip TSV    -> chunks are row ranges of the decompressed stream; a resumed
                 run has to re-read such a file from its beginning

The plan is the snapshot. Every TSV chunk carries the SHA-256 of its bytes and a
worker refuses a chunk whose bytes no longer match, so a file that is replaced
while it is being processed cannot leak into the result under the old checksum.
Parquet row groups are guarded by the file's size and modification time around
each read, and by re-hashing the file before anything is published.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
from pathlib import Path

import numpy as np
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


def _plan_tsv_gzip(spec: FileSpec, chunk_rows: int, required: list[str]) -> dict:
    h = hashlib.sha256()
    size = 0
    with open(spec.path, "rb") as raw:
        while block := raw.read(_BLOCK):
            h.update(block)
            size += len(block)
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
    except (OSError, EOFError) as exc:
        raise ScafError("INPUT_INVALID", f"{spec.name} is not a readable gzip file: {exc}") from exc
    return {"bytes": size, "sha256": h.hexdigest(), "n_rows": n, "columns": columns,
            "mode": "stream", "chunks": chunks}


def _plan_parquet(spec: FileSpec, required: list[str]) -> dict:
    h = hashlib.sha256()
    size = 0
    with open(spec.path, "rb") as raw:
        while block := raw.read(_BLOCK):
            h.update(block)
            size += len(block)
    try:
        pf = pq.ParquetFile(spec.path)
    except Exception as exc:
        raise ScafError("INPUT_INVALID", f"{spec.name} is not a readable Parquet file: {exc}") from exc
    columns = _header_columns(spec, list(pf.schema_arrow.names), required)
    chunks, start = [], 0
    for rg in range(pf.metadata.num_row_groups):
        rows = pf.metadata.row_group(rg).num_rows
        if rows:
            chunks.append({"start_row": start, "n_rows": rows, "row_group": rg})
        start += rows
    return {"bytes": size, "sha256": h.hexdigest(), "n_rows": start, "columns": columns,
            "mode": "row_group", "chunks": chunks}


def plan_inputs(specs: list[FileSpec], chunk_rows: int, required: list[str]) -> dict:
    """Fix the snapshot of all inputs. Order of ``specs`` defines row ids.

    Returns ``{"files": [...], "chunks": [...], "n_rows": N}`` where every chunk
    has a global ``chunk_id`` and the global ``row_start`` of its first row.
    """
    files, chunks = [], []
    row_start = 0
    for index, spec in enumerate(specs):
        if not Path(spec.path).is_file():
            raise ScafError("NOT_FOUND", f"input file {spec.name} does not exist ({spec.path})")
        if spec.format == "parquet":
            plan = _plan_parquet(spec, required)
        elif spec.compression == "gzip":
            plan = _plan_tsv_gzip(spec, chunk_rows, required)
        else:
            plan = _plan_tsv_plain(spec, chunk_rows, required)
        first_chunk = len(chunks)
        for chunk in plan.pop("chunks"):
            chunk.update(chunk_id=len(chunks), file=index, row_start=row_start + chunk["start_row"])
            chunks.append(chunk)
        stat = Path(spec.path).stat()
        plan["stat"] = [stat.st_size, stat.st_mtime_ns]
        if stat.st_size != plan["bytes"]:
            raise ScafError("CHECKSUM_CHANGED", f"{spec.name} changed while it was being planned")
        plan["column_names"] = {logical: spec.columns.get(logical, logical)
                                for logical in required if logical not in spec.constants}
        files.append({"path": spec.name, "abs_path": spec.path, "format": spec.format,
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


def _check_stat(payload: dict) -> None:
    try:
        stat = Path(payload["path"]).stat()
    except OSError:
        raise _changed(payload["name"]) from None
    if [stat.st_size, stat.st_mtime_ns] != list(payload["stat"]):
        raise _changed(payload["name"])


def verify_unhashed_inputs(plan: dict) -> None:
    """Before publishing: re-hash the inputs whose chunks carry no content hash (Parquet)."""
    for f in plan["files"]:
        if f["mode"] != "row_group":
            continue
        h = hashlib.sha256()
        try:
            with open(f["abs_path"], "rb") as raw:
                while block := raw.read(_BLOCK):
                    h.update(block)
        except OSError:
            raise _changed(f["path"]) from None
        if h.hexdigest() != f["sha256"]:
            raise _changed(f["path"])


def iter_payloads(plan: dict, skip: set[int] = frozenset()):
    """Yield one self-contained work item per chunk that is not in ``skip``.

    Range and row-group chunks only carry coordinates; the worker reads the
    bytes. Stream (gzip) chunks carry their decompressed lines.
    """
    for file in plan["files"]:
        chunks = plan["chunks"][file["first_chunk"]:file["first_chunk"] + file["n_chunks"]]
        todo = [c for c in chunks if c["chunk_id"] not in skip]
        if not todo:
            continue
        base = {"path": file["abs_path"], "name": file["path"], "mode": file["mode"],
                "columns": file["columns"], "constants": file["constants"], "stat": file["stat"]}
        if file["mode"] != "stream":
            for chunk in todo:
                yield {**base, **chunk}
            continue
        with gzip.open(file["abs_path"], "rb") as f:
            f.readline()
            for chunk in chunks:
                lines = list(itertools.islice(f, chunk["n_rows"]))
                if len(lines) != chunk["n_rows"]:
                    raise _changed(file["path"])
                if chunk["chunk_id"] not in skip:
                    yield {**base, **chunk, "data": b"".join(lines)}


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
    if payload["mode"] == "row_group":
        names = [payload["columns"][name] for name in wanted]
        _check_stat(payload)
        try:
            table = pq.ParquetFile(payload["path"]).read_row_group(payload["row_group"], columns=names)
        except Exception:
            raise _changed(payload["name"]) from None
        _check_stat(payload)
        if table.num_rows != n:
            raise _changed(payload["name"])
        for name in wanted:
            values = table.column(payload["columns"][name]).to_pylist()
            out[name] = [None if v is None else str(v) for v in values]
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
    plan = plan_inputs([spec], 1 << 62 if spec.format == "tsv" else 1, logical)
    out: dict[str, list] = {name: [] for name in logical}
    for payload in iter_payloads(plan):
        part = read_payload(payload, logical)
        for name in logical:
            out[name].extend(part[name])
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
            if previous.get("command") == command and isinstance(previous.get("chunk_rows"), int):
                return previous["chunk_rows"]
        except (OSError, ValueError):
            pass
    return auto_chunk_rows(specs, workers)
