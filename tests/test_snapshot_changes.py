"""Real file mutations between planning, reading and publishing (#5)."""

import gzip

import pytest

from chemotype import io_tables, manifest
from chemotype.config import make_file_spec
from chemotype.errors import ScafError
from helpers import scaf, write_catalog, write_tsv

HEADER = b"source_id\tvendor_id\tsmiles\n"
ROW = b"x\tV1\tCCC\n"


def _arguments(capsys, tmp_path, command, path):
    catalog = write_catalog(tmp_path / "catalog.json", [path.name])
    args = [command, "--catalog", catalog, "--chunk-rows", 1, "--workers", 1, "--out", tmp_path / "out"]
    if command == "scan":
        seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S", "CCC"]])
        scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q")
        args += ["--queries", tmp_path / "q"]
    return args


def _after_plan(monkeypatch, change):
    original = io_tables.plan_inputs

    def plan_then_change(*args, **kwargs):
        plan = original(*args, **kwargs)
        change()
        return plan

    monkeypatch.setattr(io_tables, "plan_inputs", plan_then_change)


@pytest.mark.parametrize("command", ["build", "scan"])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("rows", [0, 2])
def test_append_refuses_publication_even_on_resume(capsys, tmp_path, monkeypatch, command, compressed, rows):
    path = tmp_path / ("data.tsv.gz" if compressed else "data.tsv")
    encode = gzip.compress if compressed else bytes
    original = encode(HEADER + ROW * rows)
    args = _arguments(capsys, tmp_path, command, path)
    out = tmp_path / "out"
    with monkeypatch.context() as patch:
        _after_plan(patch, lambda: path.write_bytes(original + encode(ROW)))
        for _ in range(2):  # On the second run no chunk needs to be processed.
            path.write_bytes(original)
            error = scaf(capsys, *args, expect_ok=False)
            assert error["_status"] == 6 and error["error"]["code"] == "CHECKSUM_CHANGED"
            assert not (out / "manifest.json").exists()
    path.write_bytes(original)
    done = scaf(capsys, *args)
    assert done["resumed"] and done["tasks_reused"] >= rows and done["input_rows"] == rows
    assert scaf(capsys, "verify", out, "--deep")["failed"] == 0


@pytest.mark.parametrize("command", ["build", "scan"])
@pytest.mark.parametrize("damage", ["delete", "replace", "truncate", "deflate", "crc"])
def test_gzip_damage_after_plan(capsys, tmp_path, monkeypatch, command, damage):
    path = tmp_path / "data.tsv.gz"
    original = gzip.compress(HEADER + ROW * 2)
    path.write_bytes(original)
    args = _arguments(capsys, tmp_path, command, path)

    def corrupt():
        if damage == "delete":
            path.unlink()
        elif damage == "replace":
            path.write_bytes(b"not gzip")
        elif damage == "truncate":
            path.write_bytes(original[:-1])
        else:
            data = bytearray(original)
            if damage == "deflate":
                data[10] |= 6  # invalid block type, zlib.error
            else:
                data[-8] ^= 1
            path.write_bytes(data)

    _after_plan(monkeypatch, corrupt)
    error = scaf(capsys, *args, expect_ok=False)
    assert error["_status"] == 6 and error["error"]["code"] == "CHECKSUM_CHANGED"
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_gzip_corrupt_during_planning_vs_initially_corrupt(capsys, tmp_path, monkeypatch):
    path = tmp_path / "data.tsv.gz"
    path.write_bytes(gzip.compress(HEADER + ROW))
    args = _arguments(capsys, tmp_path, "build", path)
    original = gzip.open

    def replace_then_open(*args, **kwargs):
        data = bytearray(path.read_bytes())
        data[10] |= 6
        path.write_bytes(data)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(gzip, "open", replace_then_open)
        assert scaf(capsys, *args, expect_ok=False)["_status"] == 6
    assert scaf(capsys, *args, expect_ok=False)["_status"] == 3


def test_snapshot_rehashes_only_on_metadata_change(tmp_path, monkeypatch):
    path = tmp_path / "data.tsv"
    path.write_bytes(HEADER + ROW)
    plan = io_tables.plan_inputs([make_file_spec(path, None, {})], 1, ["smiles"])
    assert "stamp" not in io_tables.input_identity(plan)[0]
    with monkeypatch.context() as patch:
        patch.setattr(io_tables, "_raw_sha256", lambda _: pytest.fail("rehashing unchanged file"))
        io_tables.check_snapshot(plan)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(HEADER + ROW)
    replacement.replace(path)
    io_tables.check_snapshot(plan)  # Same bytes, different inode.
    path.write_bytes(HEADER.upper() + ROW)
    with pytest.raises(ScafError) as error:
        io_tables.check_snapshot(plan)
    assert error.value.code == "CHECKSUM_CHANGED"


def test_seed_append_stops_cluster(capsys, tmp_path, monkeypatch):
    path = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["s", "CCC"]])
    _after_plan(monkeypatch, lambda: path.write_bytes(path.read_bytes() + b"x\tCCC\n"))
    result = scaf(capsys, "cluster", "--seeds", path, "--out", tmp_path / "q", expect_ok=False)
    assert result["_status"] == 6 and not (tmp_path / "q" / "manifest.json").exists()


@pytest.mark.parametrize("command", ["scan", "cluster"])
def test_append_during_final_table_checksums(capsys, tmp_path, monkeypatch, command):
    path = tmp_path / "data.tsv"
    out = tmp_path / "out"
    if command == "cluster":
        path.write_bytes(b"seed_id\tsmiles\nS\tCCC\n")
        args = ["cluster", "--seeds", path, "--out", out]
    else:
        path.write_bytes(HEADER + ROW)
        args = _arguments(capsys, tmp_path, command, path)
    original = manifest.sha256_file

    def update_input(file):
        if file.parent == out and file.name in ("hit_index.arrow", "query_edits.parquet"):
            with path.open("ab") as f:
                f.write(ROW)
        return original(file)

    monkeypatch.setattr(manifest, "sha256_file", update_input)
    assert scaf(capsys, *args, expect_ok=False)["_status"] == 6
    assert not (out / manifest.MANIFEST).exists()
