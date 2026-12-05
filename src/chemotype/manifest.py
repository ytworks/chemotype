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
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import FORMAT_VERSION
from .errors import ScafError

MANIFEST = "manifest.json"
STATE = "_state.json"
TASKS = "_tasks"
TOOL = "scaf"                       # written into every manifest and state file
ARTIFACTS = ("queries", "index", "run")
COMMANDS_WITH_STATE = ("cluster", "build", "search", "scan")
# Everything scaf itself puts into an output directory: names at the top level, and for
# each subdirectory the exact form of the files inside. --force refuses to delete a
# directory in which it finds anything else, at any depth.
OWN_FILES = frozenset({
    MANIFEST, STATE,
    "query_members.parquet", "query_scaffolds.parquet", "query_edits.parquet", "rejected.parquet",
    "group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet", "hit_index.arrow",
})
_CHUNK_PARQUET = re.compile(r"^chunk-\d{6}\.parquet$")
OWN_DIRS = {
    TASKS: re.compile(r"^(chunk-\d{6}|shard-[0-9a-f]{2}|search-[0-9a-f]{2}|scan-chunk-\d{6})\.json$"),
    "_parts": re.compile(r"^(chunk-\d{6}|[0-9a-f]{2})\.(hits|edits)\.parquet$"),
    "spill": re.compile(r"^chunk-\d{6}\.arrow$"),
    "catalog_rows": _CHUNK_PARQUET,
    "rejected": _CHUNK_PARQUET,
    "hit_rows": _CHUNK_PARQUET,
}
SHARDS_DIR = "shards"
_SHARD_NAME = re.compile(r"^[0-9a-f]{2}$")
SHARD_FILE_NAMES = frozenset({"dict.arrow", "fp.bin", "fp_lid.bin", "popstart.bin", "members.bin", "offsets.bin"})
OWN_ENTRIES = OWN_FILES | frozenset(OWN_DIRS) | {SHARDS_DIR}
_TMP_NAME = re.compile(r"^\..+\.tmp(-\d+)?$")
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


def write_parquet_atomic(table: pa.Table, path, row_group_size: int | None = None) -> None:
    path = Path(path)
    tmp = _tmp_name(path)
    pq.write_table(table, tmp, compression="zstd", version="2.6", row_group_size=row_group_size)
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
    if data.get("tool") != TOOL or data.get("artifact") not in ARTIFACTS:
        raise ScafError("INPUT_INVALID", f"{path} was not created by scaf ({mf} is another tool's file)")
    if artifact and data.get("artifact") != artifact:
        raise ScafError("INPUT_INVALID",
                        f"{path} is a {data.get('artifact')!r} artifact, expected {artifact!r}")
    return data


def _read_own(path: Path):
    """The JSON object in ``path`` if it is a file scaf wrote, else None."""
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("tool") != TOOL:
        return None
    return data


def _registered_files(data: dict | None) -> set[str] | None:
    """Row and shard files a published manifest accounts for; None if it lists none."""
    if not data or "chunks" not in data and "shards" not in data:
        return None
    files = set()
    for chunk in data.get("chunks", []):
        for kind in chunk.get("files", {}):
            files.add(f"{kind}/chunk-{chunk['chunk_id']:06d}.parquet")
    for name, entry in data.get("shards", {}).items():
        files.update(f"{SHARDS_DIR}/{name}/{fname}" for fname in entry.get("files", {}))
    return files


def removable(out: Path) -> tuple[bool, list[str]]:
    """May --force delete this directory? Returns (it is scaf's, paths that are not).

    The directory must identify itself as scaf's: a manifest naming a scaf artifact,
    or the state file of an interrupted scaf command - the mere presence of a file
    called manifest.json proves nothing. And it must hold nothing scaf does not
    create, *at any depth*: a stray file next to the outputs, or inside
    catalog_rows/ or a shard directory, is never deleted with them. In a published
    artifact the row and shard files must also be the ones its manifest lists.
    Symbolic links are never scaf's.
    """
    manifest_data = _read_own(out / MANIFEST) if (out / MANIFEST).exists() else None
    state_data = _read_own(out / STATE) if (out / STATE).exists() else None
    own = bool(manifest_data and manifest_data.get("artifact") in ARTIFACTS) or \
        bool(state_data and state_data.get("command") in COMMANDS_WITH_STATE)
    registered = _registered_files(manifest_data)
    foreign: list[str] = []

    def is_plain_file(path: Path) -> bool:
        return path.is_file() and not path.is_symlink()

    for entry in sorted(out.iterdir(), key=lambda e: e.name):
        name = entry.name
        if _TMP_NAME.match(name) and is_plain_file(entry):
            continue
        if name in OWN_FILES:
            if not is_plain_file(entry):
                foreign.append(name)
        elif name in OWN_DIRS:
            if entry.is_symlink() or not entry.is_dir():
                foreign.append(name)
                continue
            listed = registered is not None and name in ("catalog_rows", "rejected", "hit_rows")
            for child in sorted(entry.iterdir(), key=lambda e: e.name):
                rel = f"{name}/{child.name}"
                ok = is_plain_file(child) and (bool(_TMP_NAME.match(child.name)) or (
                    bool(OWN_DIRS[name].match(child.name)) and (not listed or rel in registered)))
                if not ok:
                    foreign.append(rel)
        elif name == SHARDS_DIR:
            if entry.is_symlink() or not entry.is_dir():
                foreign.append(name)
                continue
            for shard in sorted(entry.iterdir(), key=lambda e: e.name):
                rel = f"{name}/{shard.name}"
                if shard.is_symlink() or not shard.is_dir() or not _SHARD_NAME.match(shard.name):
                    foreign.append(rel)
                    continue
                for child in sorted(shard.iterdir(), key=lambda e: e.name):
                    child_rel = f"{rel}/{child.name}"
                    ok = is_plain_file(child) and (bool(_TMP_NAME.match(child.name)) or (
                        child.name in SHARD_FILE_NAMES and (registered is None or child_rel in registered)))
                    if not ok:
                        foreign.append(child_rel)
        else:
            foreign.append(name)
    return own, foreign


def prepare_output(out, state: dict, force: bool) -> tuple[Path, bool]:
    """Create or reopen an output directory. Returns (path, resumed).

    ``state`` identifies the work (command, input checksums, setting digests).
    An unpublished directory with an identical state is resumed. A different
    or published one is only replaced with ``force``, and only if scaf made it.
    """
    out = Path(out)
    state = json.loads(canonical_json({"tool": TOOL, **state}))  # compare in JSON terms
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
                own, foreign = removable(out)
                if not own:
                    raise ScafError(
                        "OUTPUT_EXISTS",
                        f"{out} is not empty and was not created by scaf; refusing to delete it",
                        hint="Choose a new or empty --out directory.")
                if foreign:
                    raise ScafError(
                        "OUTPUT_EXISTS",
                        f"{out} holds {len(foreign)} entr{'y' if len(foreign) == 1 else 'ies'} scaf did "
                        "not create (or does not list in its manifest); refusing to delete the directory",
                        hint="Move those files away, or choose another --out.",
                        details={"foreign_entries": foreign[:20], "foreign_count": len(foreign)})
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
    manifest["tool"] = TOOL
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
