"""Malformed ownership markers must never authorize a destructive operation."""

import json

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
