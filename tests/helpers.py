"""Shared helpers: run the CLI in-process and read its single JSON result."""

import json
from pathlib import Path

from chemotype import cli


def scaf(capsys, *argv, expect_ok=True):
    capsys.readouterr()
    status = cli.main(["--quiet", *map(str, argv)])
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 1, f"stdout must be exactly one JSON line, got: {out!r}"
    result = json.loads(lines[0])
    if expect_ok:
        assert result["ok"] and status == 0, result
    else:
        assert not result["ok"] and status != 0, result
    result["_status"] = status
    return result


def write_tsv(path, header, rows):
    path = Path(path)
    path.write_text("\t".join(header) + "\n" + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_catalog(path, files, columns=None):
    data = {"files": files}
    if columns:
        data["columns"] = columns
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    return Path(path)
