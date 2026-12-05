"""Reading input tables (TSV with header, or Parquet) in resumable chunks.

TSV here means: UTF-8, one record per line, fields separated by a single tab,
no quoting or escaping. Row numbers are 1-based data rows (the header is not
counted). Planning a file reads it once to fix its byte length, SHA-256, row
count and chunk boundaries:

* plain TSV   -> chunks are byte ranges that end on a line boundary
* Parquet     -> chunks are row groups
* gzip TSV    -> chunks are row ranges of the decompressed stream; a resumed
                 run has to re-read such a file from its beginning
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
        last = header[-1:]
        while block := f.read(_BLOCK):
            h.update(block)
            newlines = np.flatnonzero(np.frombuffer(block, dtype=np.uint8) == _NEWLINE)
            first = (-(n + 1)) % chunk_rows
            for i in range(first, len(newlines), chunk_rows):
                end = pos + int(newlines[i]) + 1
                chunks.append({"start_row": chunk_row, "n_rows": chunk_rows,
                               "byte_start": chunk_byte, "byte_end": end})
                chunk_byte, chunk_row = end, chunk_row + chunk_rows
            n += len(newlines)
            pos += len(block)
            last = block[-1:]
        if pos > len(header) and last != b"\n":
            n += 1  # final line without a newline
        if n > chunk_row:
            chunks.append({"start_row": chunk_row, "n_rows": n - chunk_row,
                           "byte_start": chunk_byte, "byte_end": pos})
    return {"bytes": pos, "sha256": h.hexdigest(), "n_rows": n, "columns": columns,
            "mode": "range", "chunks": chunks}


def _plan_tsv_gzip(spec: FileSpec, chunk_rows: int, required: list[str]) -> dict:
    h = hashlib.sha256()
    size = 0
    with open(spec.path, "rb") as raw:
        while block := raw.read(_BLOCK):
            h.update(block)
            size += len(block)
    try:
        with gzip.open(spec.path, "rb") as f:
            header = f.readline()
            if not header:
                raise ScafError("INPUT_INVALID", f"{spec.name} is empty (a header line is required)")
            columns = _header_columns(spec, _split_header(header), required)
            n = sum(1 for _ in f)
    except (OSError, EOFError) as exc:
        raise ScafError("INPUT_INVALID", f"{spec.name} is not a readable gzip file: {exc}") from exc
    chunks = [{"start_row": s, "n_rows": min(chunk_rows, n - s)} for s in range(0, n, chunk_rows)]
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
             "row_start": f["row_start"], "constants": f["constants"]} for f in plan["files"]]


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
                "columns": file["columns"], "constants": file["constants"]}
        if file["mode"] != "stream":
            for chunk in todo:
                yield {**base, **chunk}
            continue
        with gzip.open(file["abs_path"], "rb") as f:
            f.readline()
            for chunk in chunks:
                lines = list(itertools.islice(f, chunk["n_rows"]))
                if len(lines) != chunk["n_rows"]:
                    raise ScafError("CHECKSUM_CHANGED", f"{file['path']} changed while it was being read")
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
        table = pq.ParquetFile(payload["path"]).read_row_group(payload["row_group"], columns=names)
        if table.num_rows != n:
            raise ScafError("CHECKSUM_CHANGED", f"{payload['name']} changed while it was being read")
        for name in wanted:
            values = table.column(payload["columns"][name]).to_pylist()
            out[name] = [None if v is None else str(v) for v in values]
        return out
    if payload["mode"] == "range":
        with open(payload["path"], "rb") as f:
            f.seek(payload["byte_start"])
            data = f.read(payload["byte_end"] - payload["byte_start"])
    else:
        data = payload["data"]
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    if len(lines) != n:
        raise ScafError("CHECKSUM_CHANGED", f"{payload['name']} changed while it was being read")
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
