"""Snapshots, checksums, atomic publication and the per-task ledger.

An output directory is *published* once ``manifest.json`` exists; that file is
written exactly once, last, after every task finished and the counts were
reconciled. Until then the directory holds ``_state.json`` (what is being
built, from which inputs and settings) and ``_tasks/`` (one record per
finished task). A rerun with identical inputs and settings resumes from the
finished tasks; anything else is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import FORMAT_VERSION
from .errors import ScafError

MANIFEST = "manifest.json"
STATE = "_state.json"
TASKS = "_tasks"
_BLOCK = 1 << 22


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest_obj(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_BLOCK):
            h.update(block)
    return h.hexdigest()


def _tmp_name(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def write_bytes_atomic(path, data: bytes) -> None:
    path = Path(path)
    tmp = _tmp_name(path)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_json_atomic(path, obj) -> None:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    write_bytes_atomic(path, text.encode("utf-8"))


def write_parquet_atomic(table: pa.Table, path) -> None:
    path = Path(path)
    tmp = _tmp_name(path)
    pq.write_table(table, tmp, compression="zstd", version="2.6")
    os.replace(tmp, path)


def write_arrow_atomic(table: pa.Table, path) -> None:
    """Uncompressed Arrow IPC file: readers memory-map it and touch only the rows they need."""
    path = Path(path)
    tmp = _tmp_name(path)
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    os.replace(tmp, path)


def read_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest(path, artifact: str | None = None) -> dict:
    """Read the manifest of a published artifact directory."""
    path = Path(path)
    if not path.exists():
        raise ScafError("NOT_FOUND", f"{path} does not exist")
    mf = path / MANIFEST
    if not mf.exists():
        raise ScafError(
            "INDEX_CORRUPT", f"{path} has no {MANIFEST}: it was never published",
            hint="The command that creates it did not finish. Rerun that command with the same "
                 "arguments to resume, or with --force to start over.")
    try:
        data = read_json(mf)
    except (OSError, ValueError) as exc:
        raise ScafError("INDEX_CORRUPT", f"{mf} is unreadable: {exc}") from exc
    if data.get("format_version") != FORMAT_VERSION:
        raise ScafError("INDEX_CORRUPT",
                        f"{mf} has format_version {data.get('format_version')!r}, "
                        f"this scaf reads {FORMAT_VERSION}")
    if artifact and data.get("artifact") != artifact:
        raise ScafError("INPUT_INVALID",
                        f"{path} is a {data.get('artifact')!r} artifact, expected {artifact!r}")
    return data


def _is_scaf_dir(path: Path) -> bool:
    return (path / MANIFEST).exists() or (path / STATE).exists()


def prepare_output(out, state: dict, force: bool) -> tuple[Path, bool]:
    """Create or reopen an output directory. Returns (path, resumed).

    ``state`` identifies the work (command, input checksums, setting digests).
    An unpublished directory with an identical state is resumed. A different
    or published one is only replaced with ``force``, and only if scaf made it.
    """
    out = Path(out)
    state = json.loads(canonical_json(state))  # compare in JSON terms
    resumed = False
    if out.exists():
        if not out.is_dir():
            raise ScafError("OUTPUT_EXISTS", f"{out} exists and is not a directory")
        entries = [p for p in out.iterdir()]
        if entries:
            published = (out / MANIFEST).exists()
            previous = None
            if (out / STATE).exists():
                try:
                    previous = read_json(out / STATE)
                except (OSError, ValueError):
                    previous = None
            if not published and previous == state and not force:
                resumed = True
            elif force:
                if not _is_scaf_dir(out):
                    raise ScafError(
                        "OUTPUT_EXISTS",
                        f"{out} is not empty and was not created by scaf; refusing to delete it",
                        hint="Choose a new or empty --out directory.")
                shutil.rmtree(out)
            elif not published and previous is not None:
                changed = _input_change(previous, state)
                if changed:
                    raise ScafError(
                        "CHECKSUM_CHANGED",
                        f"{out} holds an interrupted run whose input {changed} has changed since",
                        hint="Restore the input to resume, or pass --force to start over.")
                raise ScafError(
                    "OUTPUT_EXISTS",
                    f"{out} holds an interrupted run with different settings",
                    hint="Rerun with the original settings to resume, or pass --force to start over.")
            else:
                raise ScafError(
                    "OUTPUT_EXISTS", f"{out} already exists and is not empty",
                    hint="Pass --force to replace it, or choose another --out.")
    out.mkdir(parents=True, exist_ok=True)
    if not resumed:
        write_json_atomic(out / STATE, state)
        (out / TASKS).mkdir(exist_ok=True)
    return out, resumed


def _input_change(previous: dict, state: dict) -> str | None:
    """Name of an input whose checksum differs while everything else is equal."""
    old = {i.get("path"): i.get("sha256") for i in previous.get("inputs", [])}
    new = {i.get("path"): i.get("sha256") for i in state.get("inputs", [])}
    if old.keys() != new.keys():
        return None
    for path, digest in new.items():
        if old[path] != digest:
            return path
    return None


def publish(out: Path, manifest: dict) -> None:
    """Publish the artifact: write manifest.json once and drop the working state."""
    manifest = dict(manifest)
    manifest["format_version"] = FORMAT_VERSION
    write_json_atomic(out / MANIFEST, manifest)
    try:
        os.remove(out / STATE)
    except FileNotFoundError:
        pass


class Ledger:
    """One JSON record per finished task, registered at most once.

    A task writes its outputs under temporary names and renames them into
    place; only then is the record linked into ``_tasks/``. ``os.link`` fails
    if the record exists, so concurrent or repeated attempts register a single
    success and never append to earlier output.
    """

    def __init__(self, out: Path):
        self.out = Path(out)
        self.dir = self.out / TASKS
        self.dir.mkdir(exist_ok=True)

    def _path(self, task_id: str) -> Path:
        return self.dir / f"{task_id}.json"

    def get(self, task_id: str) -> dict | None:
        """The record of a finished task whose outputs are all still present."""
        path = self._path(task_id)
        if not path.exists():
            return None
        try:
            record = read_json(path)
        except (OSError, ValueError):
            return None
        for rel in record.get("outputs", {}):
            if not (self.out / rel).exists():
                return None
        return record

    def register(self, task_id: str, result: dict, outputs: list[str]) -> dict:
        record = {
            "task": task_id,
            "result": result,
            "outputs": {rel: sha256_file(self.out / rel) for rel in sorted(outputs)},
        }
        path = self._path(task_id)
        tmp = _tmp_name(path)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(canonical_json(record))
        try:
            os.link(tmp, path)
        except FileExistsError:
            if self.get(task_id) is None:  # stale record whose outputs vanished
                os.replace(tmp, path)
                return record
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return record

    def count(self) -> int:
        return sum(1 for _ in self.dir.glob("*.json"))
