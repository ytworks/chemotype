"""Input edge cases and failure handling: every outcome is a clean JSON result."""

import errno
import gzip
import json
import os
import signal
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import molgen
from chemotype import manifest
from helpers import scaf, write_catalog, write_tsv

SEEDS = [["S1", "Cc1ccccc1"], ["S2", "CCO"], ["S3", "c1ccc2ccccc2c1"]]


@pytest.fixture()
def queries(tmp_path, capsys):
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], SEEDS)
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    return tmp_path / "q"


def both_paths(capsys, tmp_path, queries, catalog):
    """Run build+search and scan on a catalog; return their summaries after verifying both."""
    built = scaf(capsys, "build", "--catalog", catalog, "--out", tmp_path / "index", "--workers", 1)
    searched = scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--workers", 1,
                    "--out", tmp_path / "search")
    scanned = scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--workers", 1,
                   "--out", tmp_path / "scan")
    for path in ("index", "search", "scan"):
        assert scaf(capsys, "verify", tmp_path / path)["failed"] == 0
    a = pq.read_table(tmp_path / "search" / "group_hits.parquet").drop_columns(["run_id", "shard_id", "local_id"])
    b = pq.read_table(tmp_path / "scan" / "group_hits.parquet").drop_columns(["run_id", "shard_id", "local_id"])
    assert a.to_pylist() == b.to_pylist()
    return built, searched, scanned


def test_header_only_catalog(capsys, tmp_path, queries):
    (tmp_path / "ext.tsv").write_text("source_id\tvendor_id\tsmiles\n")
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    built, searched, scanned = both_paths(capsys, tmp_path, queries, tmp_path / "catalog.json")
    assert built["input_rows"] == 0 and built["unique_scaffolds"] == 0 and built["nonempty_shards"] == 0
    assert searched["group_scaffold_hits"] == 0 and scanned["group_scaffold_hits"] == 0
    for run in ("search", "scan"):
        exp = scaf(capsys, "export", "--run", tmp_path / run, "--out", tmp_path / f"x-{run}")
        assert exp["rows_written"] == 0 and len(exp["files"]) == 3       # one empty file per group
        counts = scaf(capsys, "export", "--run", tmp_path / run, "--level", "groups", "--out", tmp_path / f"c-{run}")
        assert [g["compound_count"] for g in counts["group_counts"]] == [0, 0, 0]


def test_only_unusable_rows(capsys, tmp_path, queries):
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"],
              [["x", "a", "c1cc"], ["x", "b", ""], ["x", "c", "[Na+]"], ["x", "d", "C(C)(C)(C)(C)(C)C"]])
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    built, searched, scanned = both_paths(capsys, tmp_path, queries, tmp_path / "catalog.json")
    assert built["input_rows"] == 4 and built["rejected_rows"] == 4 and built["valid_rows"] == 0
    assert scanned["rejected_rows"] == 4 and scanned["rejected_by_reason"] == built["rejected_by_reason"]
    rejected = pq.read_table(tmp_path / "index" / "rejected" / "chunk-000000.parquet").to_pylist()
    assert [(r["vendor_id"], r["input_row"], r["error"]) for r in rejected] == [
        ("a", 1, "PARSE_ERROR"), ("b", 2, "EMPTY"), ("c", 3, "OUT_OF_SCOPE"), ("d", 4, "SANITIZE_ERROR")]


def test_empty_file_and_missing_column(capsys, tmp_path):
    (tmp_path / "ext.tsv").write_bytes(b"")
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    res = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "i", expect_ok=False)
    assert res["error"]["code"] == "INPUT_INVALID" and "header" in res["error"]["message"]
    (tmp_path / "ext.tsv").write_text("id\tsmi\nV1\tCCO\n")
    res = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "i", expect_ok=False)
    assert res["error"]["code"] == "INPUT_INVALID" and res["error"]["details"]["available_columns"] == ["id", "smi"]
    # ... and the same file works once the columns are mapped and the source is a per-file constant.
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv", "source_id": "vendorA"}],
                  {"vendor_id": "id", "smiles": "smi"})
    res = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "i2", "--workers", 1)
    assert res["valid_rows"] == 1
    row = pq.read_table(tmp_path / "i2" / "catalog_rows" / "chunk-000000.parquet").to_pylist()[0]
    assert (row["source_id"], row["vendor_id"], row["original_smiles"], row["chunk_id"]) == ("vendorA", "V1", "CCO", 0)


def test_crlf_bom_short_and_blank_lines(capsys, tmp_path, queries):
    text = ("﻿source_id\tvendor_id\tsmiles\r\n"
            "x\tV1\tOc1ccccc1\r\n"
            "\r\n"                       # blank line: a row with no SMILES
            "x\tV3\r\n"                  # short line
            "x\tV4\tCCc1ccccc1\textra\r\n"
            "x\t日本語\tCCO")     # non-ASCII id, no final newline
    (tmp_path / "ext.tsv").write_bytes(text.encode("utf-8"))
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    built, searched, scanned = both_paths(capsys, tmp_path, queries, tmp_path / "catalog.json")
    assert built["input_rows"] == 5 and built["valid_rows"] == 3 and built["rejected_by_reason"]["EMPTY"] == 2
    exp = scaf(capsys, "export", "--run", tmp_path / "search", "--out", tmp_path / "x")
    rows = [r for f in exp["files"] for r in pq.read_table(tmp_path / "x" / f["file"]).to_pylist()]
    assert sorted((r["vendor_id"], r["original_smiles"]) for r in rows) == [
        ("V1", "Oc1ccccc1"), ("V4", "CCc1ccccc1"), ("日本語", "CCO")]


def test_parquet_inputs_with_other_types_and_nulls(capsys, tmp_path):
    pq.write_table(pa.table({"seed_id": [1, 2], "smiles": ["Cc1ccccc1", "CCO"]}), tmp_path / "seeds.parquet")
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.parquet", "--out", tmp_path / "q")
    pq.write_table(pa.table({"source_id": ["s", "s", "s"], "vendor_id": [101, 102, 103],
                             "smiles": ["Oc1ccccc1", None, "CCO"]}), tmp_path / "ext.parquet")
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.parquet"}])
    built, searched, scanned = both_paths(capsys, tmp_path, tmp_path / "q", tmp_path / "catalog.json")
    assert built["valid_rows"] == 2 and built["rejected_by_reason"]["EMPTY"] == 1
    assert searched["group_compound_rows"] == 2
    exp = scaf(capsys, "export", "--run", tmp_path / "scan", "--format", "tsv", "--out", tmp_path / "x")
    ids = sorted(line.split("\t")[3] for f in exp["files"]
                 for line in (tmp_path / "x" / f["file"]).read_text().splitlines()[1:])
    assert ids == ["101", "103"]


def test_corrupt_gzip_and_missing_file(capsys, tmp_path):
    with gzip.open(tmp_path / "ext.tsv.gz", "wt") as f:
        f.write("source_id\tvendor_id\tsmiles\n" + "x\tV\tCCO\n" * 5000)
    data = (tmp_path / "ext.tsv.gz").read_bytes()
    (tmp_path / "ext.tsv.gz").write_bytes(data[: len(data) // 2])
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv.gz"}, {"path": "nope.tsv"}])
    res = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "i", expect_ok=False)
    assert res["error"]["code"] == "INPUT_INVALID" and "gzip" in res["error"]["message"]
    write_catalog(tmp_path / "catalog.json", [{"path": "nope.tsv"}])
    res = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "i", expect_ok=False)
    assert res["error"]["code"] == "NOT_FOUND"
    (tmp_path / "bad.json").write_text("{not json")
    res = scaf(capsys, "build", "--catalog", tmp_path / "bad.json", "--out", tmp_path / "i", expect_ok=False)
    assert res["error"]["code"] == "CONFIG_INVALID"


def test_unwritable_output_is_an_io_error(capsys, tmp_path):
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], SEEDS)
    (tmp_path / "a-file").write_text("x")
    res = scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "a-file" / "q",
               expect_ok=False)
    assert res["error"]["code"] == "IO_ERROR" and res["_status"] == 13
    assert res["error"]["details"]["errno"] == "ENOTDIR"


def test_disk_full_stops_cleanly_and_resumes(capsys, tmp_path, monkeypatch, queries):
    rows = [["x", f"V{i}", smi] for i, smi in enumerate(molgen.molecules(41, 600))]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    argv = ["build", "--catalog", tmp_path / "catalog.json", "--chunk-rows", 100, "--workers", 1,
            "--out", tmp_path / "index"]
    real = manifest.write_parquet_atomic
    calls = {"n": 0}

    def full_disk(table, path):
        calls["n"] += 1
        if calls["n"] > 5:
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return real(table, path)

    monkeypatch.setattr(manifest, "write_parquet_atomic", full_disk)
    res = scaf(capsys, *argv, expect_ok=False)
    assert res["error"]["code"] == "IO_ERROR" and res["error"]["details"]["errno"] == "ENOSPC"
    assert "resume" in res["error"]["hint"]
    assert not (tmp_path / "index" / "manifest.json").exists()
    monkeypatch.setattr(manifest, "write_parquet_atomic", real)
    res = scaf(capsys, *argv)
    assert res["resumed"] is True and res["tasks_reused"] >= 1 and res["input_rows"] == 600
    assert scaf(capsys, "verify", tmp_path / "index", "--deep")["failed"] == 0


def test_sigterm_stops_with_a_json_error_and_the_rerun_resumes(tmp_path):
    rows = [["x", f"V{i}", smi] for i, smi in enumerate(molgen.molecules(43, 40000))]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    argv = [sys.executable, "-m", "chemotype.cli", "--quiet", "build", "--catalog", str(tmp_path / "catalog.json"),
            "--chunk-rows", "1000", "--workers", "2", "--out", str(tmp_path / "index")]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    tasks = tmp_path / "index" / "_tasks"
    deadline = time.time() + 120
    while time.time() < deadline and (not tasks.exists() or len(list(tasks.glob("*.json"))) < 3):
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=120)
    result = json.loads(out.strip().splitlines()[-1])
    assert proc.returncode == 130 and result["error"]["code"] == "INTERRUPTED"
    assert not (tmp_path / "index" / "manifest.json").exists()
    done = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert done.returncode == 0 and result["resumed"] is True and result["tasks_reused"] >= 3
    assert result["input_rows"] == 40000
    check = subprocess.run([sys.executable, "-m", "chemotype.cli", "--quiet", "verify", str(tmp_path / "index"),
                            "--deep"], capture_output=True, text=True, timeout=600)
    assert json.loads(check.stdout)["failed"] == 0


def test_results_carry_the_measurements_of_the_design(capsys, tmp_path, queries):
    rows = [["x", f"V{i}", smi] for i, smi in enumerate(molgen.molecules(47, 800))]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    built, searched, scanned = both_paths(capsys, tmp_path, queries, tmp_path / "catalog.json")
    assert set(built["timings"]) == {"plan_s", "normalize_s", "index_s", "publish_s"}
    assert built["rows_per_s"] > 0 and built["temp_disk_high_water_bytes"] > 0
    assert set(searched["timings"]) == {"score_s", "write_s"} and searched["pairs_per_s"] > 0
    assert set(scanned["timings"]) == {"plan_s", "scan_s", "write_s"} and scanned["rows_per_s"] > 0
    exp = scaf(capsys, "export", "--run", tmp_path / "search", "--out", tmp_path / "x")
    assert exp["bytes_written"] > 0 and exp["rows_per_s"] > 0 and exp["bytes_per_s"] > 0
    for result in (built, searched, scanned, exp):
        assert result["peak_rss_mb"]["main"] > 0
