"""Malformed ownership markers must never authorize a destructive operation."""

import json

import numpy as np
import pyarrow as pa
import pytest

from chemotype import FORMAT_VERSION, export, manifest
from chemotype.errors import ScafError
from helpers import scaf


@pytest.mark.parametrize("field", ["old", "new"])
@pytest.mark.parametrize("value", [None, "not-a-list", {}, [3], ["../groups.tsv"]])
def test_broken_export_journal_never_rolls_back(tmp_path, field, value):
    journal = {"tool": "scaf", "phase": "new", "old": [], "new": ["groups.tsv"]}
    journal[field] = value
    (tmp_path / export.JOURNAL).write_text(json.dumps(journal))
    (tmp_path / "groups.tsv").write_text("keep")
    with pytest.raises(ScafError) as error:
        export.recover(tmp_path)
    assert error.value.code == "OUTPUT_EXISTS"
    assert (tmp_path / "groups.tsv").read_text() == "keep"
    assert (tmp_path / export.JOURNAL).is_file()


@pytest.mark.parametrize("data", [
    [], {"tool": "scaf", "artifact": []},
    {"tool": "scaf", "artifact": "run", "mode": "build", "format_version": FORMAT_VERSION},
    {"tool": "scaf", "artifact": "index", "chunks": None, "format_version": FORMAT_VERSION},
])
def test_invalid_manifest_cannot_identify_a_command(tmp_path, capsys, data):
    path = tmp_path / manifest.MANIFEST
    path.write_text(json.dumps(data))
    result = scaf(capsys, "inspect", tmp_path, expect_ok=False)
    assert result["_status"] in (3, 7)
    with pytest.raises(ScafError) as error:
        manifest.prepare_output(tmp_path, {"command": "build"}, force=True)
    assert error.value.code == "OUTPUT_EXISTS"
    assert path.read_text() == json.dumps(data)


@pytest.mark.parametrize("command", ["build", "scan"])
@pytest.mark.parametrize("number", [999999, 1000000])
def test_force_handles_wide_chunk_numbers(tmp_path, command, number):
    out, _ = manifest.prepare_output(tmp_path / "out", {"command": command}, False)
    name = f"chunk-{number:06d}"
    task = name if command == "build" else f"scan-{name}"
    intermediate = f"spill/{name}.arrow" if command == "build" else f"_parts/{name}.hits.parquet"
    rows = "catalog_rows" if command == "build" else "hit_rows"
    for rel in [f"_tasks/{task}.json", intermediate, f"{rows}/{name}.parquet", f"rejected/{name}.parquet"]:
        (out / rel).parent.mkdir(exist_ok=True)
        (out / rel).touch()
    assert manifest.removable(out) == (True, [])
    (out / intermediate).unlink()
    (out / intermediate).parent.rmdir()
    data = {"artifact": "index"} if command == "build" else {"artifact": "run", "mode": "scan"}
    manifest.publish(out, {**data, "chunks": [{"chunk_id": number, "files": {rows: "", "rejected": ""}}]})
    assert manifest.removable(out) == (True, [])
    extra = f"{rows}/chunk-1000001.parquet"
    (out / extra).touch()
    assert manifest.removable(out) == (True, [extra])


@pytest.mark.parametrize("number", [99999, 100000])
def test_wide_part_number_in_export_and_journal(tmp_path, number):
    name = f"G0001.part-{number:05d}.parquet"
    (tmp_path / name).touch()
    record = {"artifact": "export", "tool": "scaf", "files": [{"file": name}]}
    (tmp_path / export.EXPORT_MANIFEST).write_text(json.dumps(record))
    assert name in export._check_out(tmp_path, True)[1]
    journal = {"tool": "scaf", "phase": "old", "old": [name], "new": [name]}
    (tmp_path / export.JOURNAL).write_text(json.dumps(journal))
    assert export.recover(tmp_path) == "rolled back"
    assert (tmp_path / name).exists()


@pytest.mark.parametrize("name", ["G0001.part-1234.tsv", "G0001.part-000001.tsv", "G0001.part-100000.tsv\n"])
def test_export_lookalikes_are_not_accepted(name):
    assert not export._own_name(name)


def test_part_order_across_padding_boundary(tmp_path, monkeypatch):
    # Exercise the real part counter and manifest order without creating 100,001 files.
    n = 100001
    hits = pa.table({"group_id": ["G0001"], "kind": ["ACYCLIC"], "target_key": ["CCC"],
                     "reasons": [3], "reason_names": ["IDENTITY+SIMILARITY"], "score_num": [5],
                     "score_den": [5], "best_reference_key": ["CCC"], "member_count": [n]})
    rows = pa.table({"row_id": np.arange(n, dtype=np.uint64), "source_id": pa.repeat("x", n),
                     "vendor_id": pa.repeat("v", n), "original_smiles": pa.repeat("CCC", n),
                     "_hit": np.zeros(n, dtype=np.int64)})

    class Counter:
        def __init__(self, *args):
            self.rows = 0

        def write(self, table):
            self.rows += table.num_rows

        def close(self):
            pass

    monkeypatch.setattr(export.runs, "HitIndex", lambda _: None)
    monkeypatch.setattr(export, "_scan_rows", lambda *_: rows)
    monkeypatch.setattr(export, "_Sink", Counter)
    files = export._export_compounds(tmp_path, {"mode": "scan"}, hits, ["G0001"], {"G0001": n},
                                     tmp_path, "tsv", None, 1, lambda *a, **k: None)
    assert len(files) == n
    assert all(f["file"] == f"G0001.part-{i:05d}.tsv" for i, f in enumerate(files))
