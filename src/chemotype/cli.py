"""`scaf` command line. Built for programmatic callers.

Contract (also returned by `scaf describe`):

* stdout carries exactly one JSON object per invocation, on one line.
  Success: ``{"ok": true, "command": ..., ...}``.
  Failure: ``{"ok": false, "command": ..., "error": {"code", "message", "hint"}}``.
* stderr carries progress as JSON Lines (silence with --quiet). Never parse it
  for results.
* The exit status is 0 on success and a fixed number per error code otherwise.
* Nothing is ever asked interactively. Existing output is never overwritten
  unless --force is given.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import resource
import signal
import sys
import threading
import time
import traceback

from . import FORMAT_VERSION, __version__
from .errors import ERROR_CODES, ScafError

# --------------------------------------------------------------------------
# Command specification: the single source for argparse and `scaf describe`.
# --------------------------------------------------------------------------

_WORKERS = {"flags": ["--workers"], "type": "int", "default": None,
            "help": "Worker processes. Default: all CPUs available to the process."}
_FORCE = {"flags": ["--force"], "type": "flag",
          "help": "Replace an existing output created by scaf instead of failing or resuming."}
_CHUNK = {"flags": ["--chunk-rows"], "type": "int", "default": None,
          "help": "Rows per work unit (and per resume unit). Default: sized from the input so every "
                  "worker gets several chunks, between 5000 and 200000. Parquet row groups larger than "
                  "this are split."}
_RUN_CONFIG = {"flags": ["--config"], "type": "path", "default": None,
               "help": "run.yml. Defaults: search_threshold \"0.75\", edit_rules []."}
_THRESHOLD = {"flags": ["--threshold"], "type": "str", "default": None,
              "help": "Override search_threshold, e.g. 0.75 (read as an exact decimal string)."}
_EDIT_RULES = {"flags": ["--edit-rules"], "type": "str", "default": None,
               "help": "Override edit_rules: comma-separated rule names, or 'none'."}

COMMANDS = [
    {
        "name": "cluster",
        "summary": "Group the reference compounds by scaffold similarity (creates a queries directory).",
        "args": [
            {"flags": ["--seeds"], "type": "path", "required": True,
             "help": "Reference compounds: TSV with header or Parquet, columns seed_id and smiles. "
                     "seed_id must be non-empty and unique."},
            {"flags": ["--config"], "type": "path", "default": None,
             "help": "chem.yml. Defaults to profile scaf-chem-v1 with cluster_threshold \"0.65\"."},
            {"flags": ["--out"], "type": "path", "required": True, "help": "Output directory (queries artifact)."},
            _FORCE,
        ],
        "writes": ["query_members.parquet", "query_scaffolds.parquet", "query_edits.parquet",
                   "rejected.parquet", "manifest.json"],
    },
    {
        "name": "build",
        "summary": "Build the persistent scaffold index of an external catalog (for repeated searches).",
        "args": [
            {"flags": ["--catalog"], "type": "path", "required": True,
             "help": "catalog.json listing the external files (columns source_id, vendor_id, smiles)."},
            {"flags": ["--config"], "type": "path", "default": None,
             "help": "chem.yml. Must describe the same chemistry as the queries it will be searched with."},
            {"flags": ["--out"], "type": "path", "required": True, "help": "Output directory (index artifact)."},
            _WORKERS, _CHUNK, _FORCE,
        ],
        "writes": ["catalog_rows/", "rejected/", "shards/", "manifest.json"],
    },
    {
        "name": "search",
        "summary": "Search a persistent index with a queries directory (creates a run directory).",
        "args": [
            {"flags": ["--queries"], "type": "path", "required": True, "help": "Queries directory from `scaf cluster`."},
            {"flags": ["--index"], "type": "path", "required": True, "help": "Index directory from `scaf build`."},
            _RUN_CONFIG, _THRESHOLD, _EDIT_RULES,
            {"flags": ["--out"], "type": "path", "required": True, "help": "Output directory (run artifact)."},
            {"flags": ["--engine"], "type": "str", "default": "cpu",
             "choices": ["cpu", "gpu", "auto", "reference"],
             "help": "cpu: native AND+popcount kernel on --workers processes. gpu: CuPy tiles, one process "
                     "per device (GPU_UNAVAILABLE if none can be used). auto: whichever is estimated to "
                     "finish first; falls back to cpu when no idle GPU exists. reference: slow all-pairs "
                     "oracle for small data. All engines write identical tables."},
            {"flags": ["--gpu-devices"], "type": "str", "default": "auto",
             "help": "GPUs for --engine gpu/auto. auto: idle devices only (never one another process is "
                     "using). Or CUDA indices such as 0 or 0,1, taken as given. See `scaf doctor`."},
            {"flags": ["--gpu-count"], "type": "int", "default": 1,
             "help": "How many idle GPUs --gpu-devices auto may take."},
            _WORKERS, _FORCE,
        ],
        "writes": ["group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet", "manifest.json"],
    },
    {
        "name": "scan",
        "summary": "Search raw external files once, without building an index (creates a run directory).",
        "args": [
            {"flags": ["--queries"], "type": "path", "required": True, "help": "Queries directory from `scaf cluster`."},
            {"flags": ["--catalog"], "type": "path", "required": True, "help": "catalog.json listing the external files."},
            _RUN_CONFIG, _THRESHOLD, _EDIT_RULES,
            {"flags": ["--out"], "type": "path", "required": True, "help": "Output directory (run artifact)."},
            {"flags": ["--strategy"], "type": "str", "default": "auto", "choices": ["auto", "inverted", "block"],
             "help": "Candidate generation per chunk: inverted index (prefix filter), direct block "
                     "matching, or pick per chunk from the measured load. Results are identical."},
            _WORKERS, _CHUNK, _FORCE,
        ],
        "writes": ["group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet",
                   "hit_rows/", "rejected/", "manifest.json"],
    },
    {
        "name": "export",
        "summary": "Export the results of a run: per-group counts, or every matching external compound.",
        "args": [
            {"flags": ["--run"], "type": "path", "required": True, "help": "Run directory from `scaf search` or `scaf scan`."},
            {"flags": ["--level"], "type": "str", "default": "compounds", "choices": ["groups", "scaffolds", "compounds"],
             "help": "groups: scaffold and compound-row counts per group (cheap, no SMILES read). "
                     "scaffolds: one row per (group, hit scaffold). compounds: one row per (group, external row)."},
            {"flags": ["--group"], "type": "str", "default": None, "help": "Only this group id, e.g. G0001. Default: all groups."},
            {"flags": ["--format"], "type": "str", "default": "parquet", "choices": ["parquet", "tsv"], "help": "Output file format."},
            {"flags": ["--out"], "type": "path", "required": True,
             "help": "Output directory. compounds: one file per group (<group_id>.parquet, split into "
                     "parts when large). groups/scaffolds: a single file."},
            {"flags": ["--index"], "type": "path", "default": None,
             "help": "Index directory, if it moved since the search. Default: the path recorded in the run."},
            {"flags": ["--part-rows"], "type": "int", "default": 5000000, "help": "Maximum rows per compounds output file."},
            _FORCE,
        ],
        "writes": ["groups.<fmt> | scaffolds.<fmt> | <group_id>[.part-NNNNN].<fmt>"],
    },
    {
        "name": "verify",
        "summary": "Run the consistency checks on a queries, index or run directory.",
        "args": [
            {"flags": ["path"], "type": "path", "required": True, "help": "A directory created by scaf."},
            {"flags": ["--index"], "type": "path", "default": None, "help": "For runs: index directory if it moved."},
            {"flags": ["--deep"], "type": "flag", "help": "Also recompute file checksums and fingerprint popcounts."},
        ],
        "writes": [],
    },
    {
        "name": "inspect",
        "summary": "Show what a directory created by scaf contains (manifest, counts, progress) without reading the data.",
        "args": [{"flags": ["path"], "type": "path", "required": True, "help": "A directory created by scaf."}],
        "writes": [],
    },
    {
        "name": "doctor",
        "summary": "Check this installation: versions, CPU kernel, GPUs and their current use, and a built-in "
                   "end-to-end example. Run it first on a new machine.",
        "args": [
            {"flags": ["--skip-selftest"], "type": "flag", "help": "Only report the environment; do not run the example."},
        ],
        "writes": [],
    },
    {
        "name": "init",
        "summary": "Write template chem.yml, run.yml and catalog.json into a directory.",
        "args": [
            {"flags": ["--out"], "type": "path", "default": ".", "help": "Directory for the templates."},
            _FORCE,
        ],
        "writes": ["chem.yml", "run.yml", "catalog.json"],
    },
    {
        "name": "describe",
        "summary": "Print the machine-readable description of every command, config key, output table and error code.",
        "args": [],
        "writes": [],
    },
]

_TYPES = {"int": int, "str": str, "path": str}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ScafError("USAGE", message, hint="Run `scaf describe` for the full command reference.")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="scaf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"scaf {__version__}")
    parser.add_argument("--quiet", action="store_true", help="No progress events on stderr.")
    parser.add_argument("--pretty", action="store_true", help="Indent the JSON result.")
    sub = parser.add_subparsers(dest="command", parser_class=_Parser)
    for spec in COMMANDS:
        p = sub.add_parser(spec["name"], help=spec["summary"], description=spec["summary"])
        for arg in spec["args"]:
            flags = arg["flags"]
            if arg["type"] == "flag":
                p.add_argument(*flags, action="store_true", help=arg["help"])
                continue
            kwargs = {"type": _TYPES[arg["type"]], "help": arg["help"]}
            if "choices" in arg:
                kwargs["choices"] = arg["choices"]
            if flags[0].startswith("-"):
                kwargs["required"] = arg.get("required", False)
                kwargs["default"] = arg.get("default")
            p.add_argument(*flags, **kwargs)
    return parser


class Log:
    """Progress events as JSON Lines on stderr."""

    def __init__(self, quiet: bool):
        self.quiet = quiet
        self.start = time.monotonic()

    def __call__(self, event: str, **fields) -> None:
        if self.quiet:
            return
        record = {"event": event, "elapsed_s": round(time.monotonic() - self.start, 3), **fields}
        print(json.dumps(record, ensure_ascii=False), file=sys.stderr, flush=True)


def default_workers() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _workers(args) -> int:
    if args.workers is None:
        return default_workers()
    if args.workers < 1:
        raise ScafError("USAGE", "--workers must be at least 1")
    return args.workers


def _run_config(args):
    from .config import load_run_config
    rules = None
    if args.edit_rules is not None:
        rules = [] if args.edit_rules.strip().lower() in ("", "none") else \
            [r.strip() for r in args.edit_rules.split(",") if r.strip()]
    return load_run_config(args.config, args.threshold, rules)


# --------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------

def _cmd_cluster(args, log):
    from .config import load_chem_config
    from .queries import run_cluster
    return run_cluster(args.seeds, load_chem_config(args.config), args.out, args.force, log)


def _cmd_build(args, log):
    from .config import load_catalog, load_chem_config
    from .index_build import run_build
    if args.chunk_rows is not None and args.chunk_rows < 1:
        raise ScafError("USAGE", "--chunk-rows must be at least 1")
    return run_build(load_catalog(args.catalog), load_chem_config(args.config), args.out,
                     workers=_workers(args), chunk_rows=args.chunk_rows, force=args.force, log=log)


def _cmd_search(args, log):
    from .search import run_search
    return run_search(args.queries, args.index, _run_config(args), args.out, engine=args.engine,
                      workers=_workers(args), force=args.force, log=log,
                      gpu_devices=args.gpu_devices, gpu_count=args.gpu_count)


def _cmd_scan(args, log):
    from .config import load_catalog
    from .scan import run_scan
    if args.chunk_rows is not None and args.chunk_rows < 1:
        raise ScafError("USAGE", "--chunk-rows must be at least 1")
    return run_scan(args.queries, load_catalog(args.catalog), _run_config(args), args.out,
                    strategy=args.strategy, workers=_workers(args), chunk_rows=args.chunk_rows,
                    force=args.force, log=log)


def _cmd_export(args, log):
    from .export import run_export
    if args.part_rows < 1:
        raise ScafError("USAGE", "--part-rows must be at least 1")
    return run_export(args.run, args.level, args.out, group=args.group, fmt=args.format,
                      index=args.index, part_rows=args.part_rows, force=args.force, log=log)


def _cmd_verify(args, log):
    from .verify import run_verify
    return run_verify(args.path, index=args.index, deep=args.deep, log=log)


def _cmd_inspect(args, log):
    from .verify import run_inspect
    return run_inspect(args.path)


def _cmd_doctor(args, log):
    from .doctor import run_doctor
    return run_doctor(selftest=not args.skip_selftest, log=log)


def _cmd_init(args, log):
    from . import chem, config
    from .manifest import write_bytes_atomic
    out = os.path.abspath(args.out)
    files = {
        "chem.yml": config.CHEM_YML_TEMPLATE.format(rdkit=chem.rdkit_version()),
        "run.yml": config.RUN_YML_TEMPLATE,
        "catalog.json": json.dumps(config.CATALOG_JSON_TEMPLATE, indent=2) + "\n",
    }
    existing = [name for name in files if os.path.exists(os.path.join(out, name))]
    if existing and not args.force:
        raise ScafError("OUTPUT_EXISTS", f"{existing} already exist in {out}",
                        hint="Pass --force to overwrite them, or choose another --out.")
    os.makedirs(out, exist_ok=True)
    for name, text in files.items():
        write_bytes_atomic(os.path.join(out, name), text.encode("utf-8"))
    return {"out": out, "files": sorted(files)}


def _cmd_describe(args, log):
    from .describe import describe
    return describe(COMMANDS)


_HANDLERS = {"cluster": _cmd_cluster, "build": _cmd_build, "search": _cmd_search, "scan": _cmd_scan,
             "export": _cmd_export, "verify": _cmd_verify, "inspect": _cmd_inspect, "doctor": _cmd_doctor,
             "init": _cmd_init, "describe": _cmd_describe}


def _emit(result: dict, pretty: bool) -> None:
    text = json.dumps(result, ensure_ascii=False, indent=2 if pretty else None)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _peak_rss_mb() -> dict:
    """Peak resident memory of this process and of its largest finished worker."""
    scale = 1024 if sys.platform != "darwin" else 1024 * 1024   # ru_maxrss: KiB on Linux, bytes on macOS
    return {"main": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1),
            "largest_worker": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale, 1)}


def _io_error(exc: OSError) -> ScafError:
    name = errno.errorcode.get(exc.errno, "") if exc.errno else ""
    hints = {
        "ENOSPC": "The disk is full. Free space and rerun the same command; it resumes from the finished tasks.",
        "EDQUOT": "The disk quota is exhausted. Free space and rerun the same command to resume.",
        "EACCES": "Permission denied. With Docker, run with --user \"$(id -u):$(id -g)\" so the mounted "
                  "directory is writable, or fix the permissions; then rerun.",
        "EROFS": "The file system is read-only. Choose a writable --out.",
        "ENOTDIR": "A component of the path is a file, not a directory. Choose another path.",
        "EMFILE": "Too many open files. Raise the limit (ulimit -n) or lower --workers, then rerun.",
    }
    details = {"errno": name or exc.errno}
    if exc.filename:
        details["path"] = str(exc.filename)
    return ScafError("IO_ERROR", f"{type(exc).__name__}: {exc}",
                     hint=hints.get(name, "Fix the cause and rerun the same command; unfinished work is resumed."),
                     details=details)


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    pretty = "--pretty" in argv
    command = None
    previous_handler = None
    if threading.current_thread() is threading.main_thread():
        previous_handler = signal.signal(signal.SIGTERM, _on_sigterm)   # `docker stop` == Ctrl-C
    try:
        args = build_parser().parse_args(argv)
        command = args.command
        if command is None:
            raise ScafError("USAGE", "no command given",
                            hint="Commands: " + ", ".join(c["name"] for c in COMMANDS)
                                 + ". Run `scaf describe` for details.")
        log = Log(args.quiet)
        started = time.monotonic()
        result = _HANDLERS[command](args, log)
        _emit({"ok": True, "command": command, **result,
               "elapsed_s": round(time.monotonic() - started, 3), "peak_rss_mb": _peak_rss_mb()}, pretty)
        return 0
    except ScafError as err:
        _emit({"ok": False, "command": command, "error": err.to_json()}, pretty)
        return err.exit_status
    except KeyboardInterrupt:
        err = ScafError("INTERRUPTED", "interrupted by signal",
                        hint="Rerun the same command to resume from the finished tasks.")
        _emit({"ok": False, "command": command, "error": err.to_json()}, pretty)
        return err.exit_status
    except OSError as exc:
        err = _io_error(exc)
        _emit({"ok": False, "command": command, "error": err.to_json()}, pretty)
        return err.exit_status
    except Exception as exc:  # anything unexpected is a bug; keep stdout parseable
        traceback.print_exc(file=sys.stderr)
        _emit({"ok": False, "command": command,
               "error": {"code": "INTERNAL", "message": f"{type(exc).__name__}: {exc}",
                         "hint": "Unexpected failure; the traceback is on stderr."}}, pretty)
        return ERROR_CODES["INTERNAL"][0]
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    sys.exit(main())
