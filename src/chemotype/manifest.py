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
# What each scaf command writes into its output directory. --force deletes a directory
# only if everything in it, at any depth, is something *that* command writes there: a
# file of another artifact type (say query_members.parquet copied into an index) or a
# private file whose name merely looks like a scaf temporary file is in the way.
# :06d is a minimum width. Reject extra leading zeros on wider numbers.
_CHUNK = r"chunk-(?:[0-9]{6}|[1-9][0-9]{6,})"
_CHUNK_PARQUET = _CHUNK + r"\.parquet"
LAYOUTS = {
    "cluster": {
        "files": {"query_members.parquet", "query_scaffolds.parquet", "query_edits.parquet", "rejected.parquet"},
        "dirs": {TASKS: None},                                   # no task records
    },
    "build": {
        "files": set(),
        "dirs": {TASKS: rf"({_CHUNK}|shard-[0-9a-f]{{2}})\.json",
                 "spill": _CHUNK + r"\.(arrow|rejected\.parquet)|shard-[0-9a-f]{2}\.rejected\.bin",
                 "catalog_rows": _CHUNK_PARQUET, "rejected": _CHUNK_PARQUET},
        "shards": True,
        "work_dir": "spill",
    },
    "search": {
        "files": {"group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet"},
        "dirs": {TASKS: r"search-[0-9a-f]{2}\.json", "_parts": r"[0-9a-f]{2}\.(hits|edits)\.parquet"},
        "work_dir": "_parts",
    },
    "scan": {
        "files": {"group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet", "hit_index.arrow"},
        "dirs": {TASKS: rf"scan-{_CHUNK}\.json", "_parts": _CHUNK + r"\.(hits|edits)\.parquet",
                 "hit_rows": _CHUNK_PARQUET, "rejected": _CHUNK_PARQUET},
        "work_dir": "_parts",
    },
}
COMMAND_OF_ARTIFACT = {"queries": "cluster", "index": "build"}      # runs: their manifest's "mode"
SHARDS_DIR = "shards"
_SHARD_NAME = re.compile(r"^[0-9a-f]{2}$")
SHARD_FILE_NAMES = frozenset({"dict.arrow", "fp.bin", "fp_lid.bin", "popstart.bin", "members.bin", "offsets.bin"})
# Temporary names scaf itself uses: ".<final name>.tmp-<pid>" (atomic writes) and
# ".<final name>.tmp" (spill and export files). Accepted only around a *valid* final
# name, and only in an unpublished directory - a finished artifact has none.
_TMP_NAME = re.compile(r"^\.(?P<base>.+)\.tmp(-\d+)?$")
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


class _Atomic:
    """Write to ``.<name>.tmp-<pid>`` and rename into place; the temporary file never
    outlives a failure of this process (only a hard kill can leave one behind)."""

    def __init__(self, path):
        self.path = Path(path)
        self.tmp = _tmp_name(self.path)

    def __enter__(self) -> Path:
        return self.tmp

    def __exit__(self, kind, exc, tb):
        if kind is not None:                 # writing failed
            _unlink_quietly(self.tmp)
            return False
        try:
            os.replace(self.tmp, self.path)
        except BaseException:                # renaming failed
            _unlink_quietly(self.tmp)
            raise
        return False


def _unlink_quietly(path: Path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def write_bytes_atomic(path, data: bytes) -> None:
    with _Atomic(path) as tmp:
        with open(tmp, "wb") as f:
            f.write(data)


def write_json_atomic(path, obj) -> None:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    write_bytes_atomic(path, text.encode("utf-8"))


def write_parquet_atomic(table: pa.Table, path, row_group_size: int | None = None) -> None:
    with _Atomic(path) as tmp:
        pq.write_table(table, tmp, compression="zstd", version="2.6", row_group_size=row_group_size)


def write_arrow_atomic(table: pa.Table, path) -> None:
    """Uncompressed Arrow IPC file: readers memory-map it and touch only the rows they need."""
    with _Atomic(path) as tmp:
        with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def read_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_marker(path: Path) -> dict:
    """Validate the common envelope before interpreting artifact-specific fields."""
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise ScafError("INDEX_CORRUPT", f"{path} is unreadable: {exc}") from exc
    if not isinstance(data, dict):
        raise ScafError("INDEX_CORRUPT", f"{path} must contain a JSON object")
    if data.get("tool") != TOOL:
        raise ScafError("INPUT_INVALID", f"{path} was not created by scaf")
    return data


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
    data = read_marker(mf)
    if data.get("artifact") not in ARTIFACTS:
        raise ScafError("INPUT_INVALID", f"{mf} does not name a scaf artifact")
    if data.get("format_version") != FORMAT_VERSION:
        raise ScafError("INDEX_CORRUPT",
                        f"{path} was written by another version of scaf (on-disk format "
                        f"{data.get('format_version')!r}, this scaf reads {FORMAT_VERSION})",
                        hint="Recreate it with this version: rerun the command that made it with --force.")
    if data["artifact"] == "run" and data.get("mode") not in ("search", "scan"):
        raise ScafError("INDEX_CORRUPT", f"{mf} has no valid run mode")
    if not isinstance(data.get("chunks", []), list) or not isinstance(data.get("shards", {}), dict):
        raise ScafError("INDEX_CORRUPT", f"{mf} has invalid chunk or shard metadata")
    if not isinstance(data.get("counts"), dict):
        raise ScafError("INDEX_CORRUPT", f"{mf} has no valid counts")
    if data["artifact"] == "index":
        if "chunks" not in data or "shards" not in data or data.get("row_id_dtype") not in ("uint32", "uint64"):
            raise ScafError("INDEX_CORRUPT", f"{mf} has incomplete index metadata")
    elif not isinstance(data.get("files"), dict):
        raise ScafError("INDEX_CORRUPT", f"{mf} has no valid file list")
    if artifact and data.get("artifact") != artifact:
        raise ScafError("INPUT_INVALID",
                        f"{path} is a {data.get('artifact')!r} artifact, expected {artifact!r}")
    return data


def _read_own(path: Path):
    """The JSON object in ``path`` if it is a file scaf wrote, else None."""
    try:
        return read_marker(path)
    except ScafError:
        return None


def _registered_files(data: dict) -> set[str]:
    """Row and shard files a published manifest accounts for."""
    files = set()
    for chunk in data.get("chunks", []):
        for kind in chunk.get("files", {}):
            files.add(f"{kind}/chunk-{chunk['chunk_id']:06d}.parquet")
    for name, entry in data.get("shards", {}).items():
        files.update(f"{SHARDS_DIR}/{name}/{fname}" for fname in entry.get("files", {}))
    return files


def _command_of(manifest_data: dict | None, state_data: dict | None) -> str | None:
    if manifest_data:
        artifact = manifest_data.get("artifact")
        if artifact == "run":
            mode = manifest_data.get("mode")
            return mode if mode in ("search", "scan") else None
        return COMMAND_OF_ARTIFACT.get(artifact) if artifact in ARTIFACTS else None
    if state_data and state_data.get("command") in COMMANDS_WITH_STATE:
        return state_data["command"]
    return None


def _registered_work_file(out: Path, command: str, path: Path, version: int) -> bool:
    """Prove ownership of one intermediate, even after some siblings were removed."""
    pattern = LAYOUTS[command]["dirs"][path.parent.name]
    if path.is_symlink() or not path.is_file() or not re.fullmatch(pattern, path.name):
        return False
    stem = path.name.split(".", 1)[0]
    task = stem if command == "build" else f"{command}-{stem}"
    record_path = out / TASKS / f"{task}.json"
    if (out / TASKS).is_symlink() or record_path.is_symlink():
        return False
    try:
        # Ledger.get needs every output to exist, which is false midway through cleanup.
        record = read_json(record_path)
        rel = f"{path.parent.name}/{path.name}"
        return (isinstance(record, dict) and record.get("task") == task
                and record.get("format_version") == version and isinstance(record.get("outputs"), dict)
                and rel in record["outputs"] and record["outputs"][rel] == sha256_file(path))
    except (OSError, ValueError):
        return False


def removable(out: Path, *, unfinished_writes: list[Path] | None = None) -> tuple[bool, list[str]]:
    """May --force delete this directory? Returns (it is scaf's, paths that are not).

    The directory must identify itself as scaf's: a manifest naming a scaf artifact,
    or the state file of an interrupted scaf command - the mere presence of a file
    called manifest.json proves nothing. And every entry in it, at any depth, must be
    something the command that made it writes there:

    * names are checked against that command's layout, not against the union of all
      commands (a queries file inside an index is foreign);
    * a published artifact may still have ledger-backed work files if cleanup
      stopped before the state file was removed;
    * an unpublished one may hold temporary files, but only scaf's own form of them
      (".<valid name>.tmp" or ".<valid name>.tmp-<pid>");
    * symbolic links are never scaf's.
    """
    manifest_data = _read_own(out / MANIFEST) if (out / MANIFEST).exists() else None
    state_data = _read_own(out / STATE) if (out / STATE).exists() else None
    command = _command_of(manifest_data, state_data)
    if command is None or out.is_symlink():
        return False, []
    layout = LAYOUTS[command]
    published = manifest_data is not None
    cleaning = (published and state_data is not None and state_data.get("command") == command
                and state_data.get("format_version") == manifest_data.get("format_version")
                and isinstance(state_data.get("format_version"), int))
    try:
        registered = _registered_files(manifest_data) if published else None
        listed_files = set(manifest_data.get("files", {})) if published else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return False, []  # malformed metadata cannot establish ownership
    foreign: list[str] = []

    def plain_file(path: Path) -> bool:
        return path.is_file() and not path.is_symlink()

    def accept(path: Path, valid) -> bool:
        """valid(name) -> is this final name allowed here."""
        if not plain_file(path):
            return False
        match = _TMP_NAME.fullmatch(path.name)
        if match:
            if published or not valid(match.group("base")):
                return False
            if unfinished_writes is not None:
                unfinished_writes.append(path)
            return True
        return valid(path.name)

    top_files = layout["files"] & listed_files if published else layout["files"].copy()
    if published:
        top_files.add(MANIFEST)
        if cleaning:
            top_files.add(STATE)
    else:
        top_files.update((MANIFEST, STATE))  # includes .manifest.json.tmp-<pid>
    for entry in sorted(out.iterdir(), key=lambda e: e.name):
        name = entry.name
        if name == MANIFEST and not published:
            foreign.append(name)
        elif published and name == layout.get("work_dir"):
            if not cleaning or entry.is_symlink() or not entry.is_dir():
                foreign.append(name)
                continue
            for child in sorted(entry.iterdir()):
                if not _registered_work_file(out, command, child, manifest_data["format_version"]):
                    foreign.append(f"{name}/{child.name}")
        elif name in layout["dirs"]:
            if entry.is_symlink() or not entry.is_dir():
                foreign.append(name)
                continue
            pattern = layout["dirs"][name]
            regex = re.compile(pattern) if pattern else None
            check_registered = published and name in ("catalog_rows", "rejected", "hit_rows")
            for child in sorted(entry.iterdir(), key=lambda e: e.name):
                rel = f"{name}/{child.name}"
                ok = accept(child, lambda base, n=name: regex is not None and bool(regex.fullmatch(base)) and (
                    not check_registered or f"{n}/{base}" in registered))
                if not ok:
                    foreign.append(rel)
        elif name == SHARDS_DIR and layout.get("shards"):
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
                    if not accept(child, lambda base, r=rel: base in SHARD_FILE_NAMES and (
                            not published or f"{r}/{base}" in registered)):
                        foreign.append(child_rel)
        elif not accept(entry, lambda base: base in top_files):
            foreign.append(name)
    return True, foreign


def prepare_output(out, state: dict, force: bool) -> tuple[Path, bool]:
    """Create or reopen an output directory. Returns (path, resumed).

    ``state`` identifies the work (command, input checksums, setting digests).
    An unpublished directory with an identical state is resumed. A different
    or published one is only replaced with ``force``, and only if scaf made it.
    """
    out = Path(out)
    state = json.loads(canonical_json({"tool": TOOL, "format_version": FORMAT_VERSION, **state}))
    resumed = False
    if out.exists():
        if not out.is_dir():
            raise ScafError("OUTPUT_EXISTS", f"{out} exists and is not a directory")
        entries = [p for p in out.iterdir()]
        if entries:
            published = (out / MANIFEST).exists()
            previous = _read_own(out / STATE) if (out / STATE).exists() else None
            resumed = not published and previous == state and not force
            if resumed or force:
                # A hard kill can leave another PID's partial writes. They are
                # recognizable only while unpublished. Never discard finished tasks.
                unfinished = [] if resumed else None
                own, foreign = removable(out, unfinished_writes=unfinished)
                if not own:
                    raise ScafError(
                        "OUTPUT_EXISTS",
                        f"{out} is not empty and cannot be identified as a scaf directory",
                        hint="Choose a new or empty --out directory.")
                if foreign:
                    raise ScafError(
                        "OUTPUT_EXISTS",
                        f"{out} holds {len(foreign)} entr{'y' if len(foreign) == 1 else 'ies'} scaf did "
                        "not create (or does not list in its manifest)",
                        hint="Move those files away, or choose another --out.",
                        details={"foreign_entries": foreign[:20], "foreign_count": len(foreign)})
                if resumed:
                    for path in unfinished:
                        path.unlink()
                else:
                    shutil.rmtree(out)
            elif not published and previous is not None and previous.get("format_version") != FORMAT_VERSION:
                raise ScafError(
                    "OUTPUT_EXISTS",
                    f"{out} holds a run interrupted by another version of scaf (on-disk format "
                    f"{previous.get('format_version', 'before 2')}, this scaf writes {FORMAT_VERSION}); "
                    "its finished tasks cannot be reused",
                    hint="Pass --force to start over, or finish it with the scaf version that started it.")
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
    inputs = previous.get("inputs", [])
    if not isinstance(inputs, list) or not all(isinstance(i, dict) and isinstance(i.get("path"), str)
                                               for i in inputs):
        return None
    old = {i["path"]: i.get("sha256") for i in inputs}
    new = {i.get("path"): i.get("sha256") for i in state.get("inputs", [])}
    if old.keys() != new.keys():
        return None
    for path, digest in new.items():
        if old[path] != digest:
            return path
    return None


def _cleanup_work(out: Path, command: str) -> None:
    """Delete only the task outputs in the intermediate directory."""
    work = out / LAYOUTS[command]["work_dir"]
    if work.is_symlink() or not work.is_dir():
        return
    for child in work.iterdir():
        if _registered_work_file(out, command, child, FORMAT_VERSION):
            child.unlink()
    work.rmdir()  # never remove a file that was added by somebody else


def publish(out: Path, manifest: dict) -> None:
    """Commit the manifest before removing anything a resumed task would need."""
    manifest = dict(manifest)
    manifest["tool"] = TOOL
    manifest["format_version"] = FORMAT_VERSION
    write_json_atomic(out / MANIFEST, manifest)
    # A committed artifact remains usable if cleanup fails. Keep the state until
    # cleanup finishes so --force can distinguish leftovers from later additions.
    command = _command_of(manifest, None)
    try:
        if command and "work_dir" in LAYOUTS[command]:
            _cleanup_work(out, command)
        (out / STATE).unlink()
    except OSError:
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
        """The record of a finished task of this format whose outputs are all still present."""
        path = self._path(task_id)
        if not path.exists():
            return None
        try:
            record = read_json(path)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("format_version") != FORMAT_VERSION:
            return None
        for rel in record.get("outputs", {}):
            if not (self.out / rel).exists():
                return None
        return record

    def discard(self, task_id: str) -> None:
        try:
            os.remove(self._path(task_id))
        except FileNotFoundError:
            pass

    def keep_verified(self, expected: dict[str, str]) -> list[str]:
        """Drop records of input tasks that did not record exactly the expected input hash.

        ``expected`` maps task id -> SHA-256 of the input chunk it must have processed.
        Returns the ids that were dropped; those tasks run again.
        """
        dropped = []
        for task_id, digest in expected.items():
            path = self._path(task_id)
            if not path.exists():
                continue
            record = self.get(task_id)
            if record is None or record.get("result", {}).get("input_sha256") != digest:
                self.discard(task_id)
                dropped.append(task_id)
        return dropped

    def register(self, task_id: str, result: dict, outputs: list[str]) -> dict:
        record = {
            "task": task_id,
            "format_version": FORMAT_VERSION,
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
