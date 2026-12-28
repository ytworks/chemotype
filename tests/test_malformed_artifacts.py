"""Malformed files must produce a diagnostic in the CLI's JSON result."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chemotype import FORMAT_VERSION, keys, manifest
from chemotype.errors import ScafError
from helpers import scaf, write_catalog, write_tsv


@pytest.mark.parametrize("name", ["manifest.json", "export.json", "_state.json"])
@pytest.mark.parametrize("text", ['{"tool":', "[1, 2]", "null"])
def test_inspect_broken_marker(capsys, tmp_path, name, text):
    (tmp_path / name).write_text(text)
    result = scaf(capsys, "inspect", tmp_path, expect_ok=False)
    assert result["_status"] == 7 and result["error"]["code"] == "INDEX_CORRUPT"


@pytest.mark.parametrize("name, record", [
    ("export.json", {"tool": "other", "artifact": "export"}),
    ("export.json", {"tool": "scaf", "artifact": "index"}),
    ("_state.json", {"tool": "other", "command": "build"}),
    ("_state.json", {"tool": "scaf", "command": "rm"}),
    ("_state.json", {"tool": "scaf", "command": ["build"]}),
])
def test_inspect_foreign_marker(capsys, tmp_path, name, record):
    (tmp_path / name).write_text(json.dumps({"format_version": FORMAT_VERSION, **record}))
    result = scaf(capsys, "inspect", tmp_path, expect_ok=False)
    assert result["_status"] == 3 and result["error"]["code"] == "INPUT_INVALID"
    assert "next_steps" not in result


def test_inspect_old_state_and_valid_export(capsys, tmp_path):
    state = tmp_path / "_state.json"
    state.write_text(json.dumps({"tool": "scaf", "command": "build", "format_version": FORMAT_VERSION - 1}))
    result = scaf(capsys, "inspect", tmp_path, expect_ok=False)
    assert result["_status"] == 9 and result["error"]["code"] == "OUTPUT_EXISTS"
    state.unlink()
    export = {"tool": "scaf", "artifact": "export", "files": []}
    (tmp_path / "export.json").write_text(json.dumps(export))
    assert scaf(capsys, "inspect", tmp_path)["manifest"] == export


def test_incomplete_markers_cannot_be_read_or_resumed(capsys, tmp_path):
    record = {"tool": "scaf", "format_version": FORMAT_VERSION}
    state = {"command": "build", "inputs": None}
    (tmp_path / "_state.json").write_text(json.dumps({**record, **state}))
    with pytest.raises(ScafError) as error:
        manifest.prepare_output(tmp_path, {"command": "build", "inputs": []}, False)
    assert error.value.code == "OUTPUT_EXISTS"
    (tmp_path / "export.json").write_text(json.dumps({**record, "artifact": "export", "files": None}))
    assert scaf(capsys, "inspect", tmp_path, expect_ok=False)["_status"] == 7
    (tmp_path / "manifest.json").write_text(json.dumps({**record, "artifact": "index"}))
    assert scaf(capsys, "verify", tmp_path, expect_ok=False)["_status"] == 7


@pytest.fixture
def index(capsys, tmp_path, monkeypatch):
    # Distinct keys in the same shard, followed by two rejections.
    monkeypatch.setattr(keys, "shard_of", lambda kind, key: 7)
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"],
              [["x", str(i), s] for i, s in enumerate(["CCC", "CCO", "", "[Na+]"])])
    catalog = write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    out = tmp_path / "index"
    scaf(capsys, "build", "--catalog", catalog, "--out", out, "--workers", 1)
    return out


def failed_check(capsys, path, name):
    result = scaf(capsys, "verify", path, "--deep", expect_ok=False)
    assert result["_status"] == 12 and result["error"]["code"] == "VERIFY_FAILED"
    check = next(c for c in result["error"]["details"]["checks"] if c["name"] == name)
    assert check["ok"] is False
    return check


@pytest.mark.parametrize("bad, dtype", [
    (-1, pa.int64()), (4, pa.uint64()), (2**64 - 1, pa.uint64()), (None, pa.uint64()),
])
def test_rejected_ids_validated_before_indexing(capsys, index, bad, dtype):
    path = index / "rejected" / "chunk-000000.parquet"
    table = pq.read_table(path)
    pq.write_table(table.set_column(0, "row_id", pa.array([2, bad], dtype)), path)
    data = failed_check(capsys, index, "every_row_in_exactly_one_place")["data"]
    assert data["invalid_rejected"] == 1 and data["rows_covered"] == 3


def test_duplicate_member_and_rejected_rows(capsys, index):
    shard = index / "shards" / "07"
    (shard / "members.bin").write_bytes(np.array([0, 0], dtype="<u4").tobytes())
    path = index / "rejected" / "chunk-000000.parquet"
    table = pq.read_table(path)
    pq.write_table(table.set_column(0, "row_id", pa.array([0, 0], pa.uint64())), path)
    data = failed_check(capsys, index, "every_row_in_exactly_one_place")["data"]
    assert data["duplicate_members"] == data["duplicate_rejected"] == 1
    assert data["valid_and_rejected"] == data["rows_covered"] == 1


def test_truncated_rejections(capsys, index):
    (index / "rejected" / "chunk-000000.parquet").write_bytes(b"PAR1")
    failed_check(capsys, index, "readable")


@pytest.mark.parametrize("filename", ["fp_lid.bin", "popstart.bin"])
def test_bad_shard_lookup_arrays(capsys, index, filename):
    path = index / "shards" / "07" / filename
    values = np.fromfile(path, dtype="<u4" if filename == "fp_lid.bin" else "<u8")
    values[1] = 10
    values.tofile(path)
    check = failed_check(capsys, index, "shards_consistent")
    assert filename.split(".")[0] in check["detail"]
