"""Publication is the commit point. Earlier failures must preserve resumable work."""

import errno

import pytest

from chemotype import manifest
from helpers import scaf, write_catalog, write_tsv


@pytest.fixture
def catalog(tmp_path):
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"],
              [["x", str(i), ("CCC", "CCO")[i % 2]] for i in range(100)])
    return write_catalog(tmp_path / "catalog.json", ["ext.tsv"])


@pytest.mark.parametrize("failure,status", [(OSError(errno.ENOSPC, "disk full"), 13), (KeyboardInterrupt(), 130)])
def test_failed_publication_reuses_every_build_task(tmp_path, capsys, monkeypatch, catalog, failure, status):
    out = tmp_path / "index"
    args = ["build", "--catalog", catalog, "--workers", 1, "--chunk-rows", 25, "--out"]
    original = manifest.write_json_atomic

    def fail_publish(path, data):
        if path.name == manifest.MANIFEST:
            raise failure
        original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(manifest, "write_json_atomic", fail_publish)
        assert scaf(capsys, *args, out, expect_ok=False)["_status"] == status
    assert not (out / manifest.MANIFEST).exists()
    assert len(list((out / "spill").glob("*.arrow"))) == 4
    done = scaf(capsys, *args, out)
    assert done["resumed"] and done["tasks_reused"] == 4 + 256
    assert not (out / "spill").exists() and not (out / manifest.STATE).exists()
    clean = tmp_path / "clean"
    scaf(capsys, *args, clean)
    assert (out / manifest.MANIFEST).read_bytes() == (clean / manifest.MANIFEST).read_bytes()
    assert scaf(capsys, "verify", out, "--deep")["failed"] == 0


def test_resume_cleans_pre_commit_temps_only_after_validating_ownership(tmp_path, capsys, monkeypatch, catalog):
    out = tmp_path / "index"
    args = ["build", "--catalog", catalog, "--workers", 1, "--chunk-rows", 25, "--out", out]
    with monkeypatch.context() as patch:
        patch.setenv("SCAF_FAULT_AFTER_TASKS", "1")
        scaf(capsys, *args, expect_ok=False)
    partials = [out / ".manifest.json.tmp-123", out / "spill/.chunk-000001.rejected.parquet.tmp-123",
                out / "_tasks/.chunk-000001.json.tmp-123"]
    for path in partials:
        path.write_bytes(b"interrupted")
    private = out / "spill/.notes.tmp-123"
    private.write_bytes(b"keep")
    assert scaf(capsys, *args, expect_ok=False)["_status"] == 9
    assert private.read_bytes() == b"keep" and all(p.is_file() for p in partials)
    private.unlink()
    assert scaf(capsys, *args)["tasks_reused"] == 1
    assert not (out / "spill").exists() and not any(p.exists() for p in partials)
    assert manifest.removable(out) == (True, [])


@pytest.mark.parametrize("command", ["build", "scan", "search"])
def test_force_only_accepts_registered_cleanup_leftovers(tmp_path, capsys, monkeypatch, catalog, command):
    out, q, index = tmp_path / "out", tmp_path / "q", tmp_path / "index"
    args = [command, "--workers", 1, "--out", out]
    if command != "build":
        seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["s1", "CCC"], ["s2", "CCO"]])
        scaf(capsys, "cluster", "--seeds", seeds, "--out", q)
        args += ["--queries", q]
    if command == "search":
        scaf(capsys, "build", "--catalog", catalog, "--workers", 1, "--out", index)
        args += ["--index", index]
    else:
        args += ["--catalog", catalog, "--chunk-rows", 25]
    work = out / ("spill" if command == "build" else "_parts")

    def interrupt(*_):
        files = sorted(work.iterdir())
        assert len(files) >= 2
        files[0].unlink()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(manifest, "_cleanup_work", interrupt)
        assert scaf(capsys, *args, expect_ok=False)["_status"] == 130
    assert (out / manifest.STATE).exists()
    assert scaf(capsys, "inspect", out)["published"]
    assert scaf(capsys, "verify", out, "--deep")["failed"] == 0
    path = next(work.iterdir())
    original = path.read_bytes()
    path.write_bytes(b"foreign")
    assert scaf(capsys, *args, "--force", expect_ok=False)["_status"] == 9
    assert path.read_bytes() == b"foreign"
    path.write_bytes(original)
    assert scaf(capsys, *args, "--force")["ok"]
    assert not work.exists() and not (out / manifest.STATE).exists()
    # Once cleanup is complete even a byte-identical file copied back is foreign.
    work.mkdir()
    path.write_bytes(original)
    assert scaf(capsys, *args, "--force", expect_ok=False)["_status"] == 9
    assert path.read_bytes() == original
