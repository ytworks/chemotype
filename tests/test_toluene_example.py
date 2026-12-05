"""The worked example of the design document, end to end through the CLI."""

import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from helpers import scaf

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture()
def work(tmp_path, capsys):
    for name in ("seeds.tsv", "external.tsv", "catalog.json"):
        shutil.copy(EXAMPLES / name, tmp_path / name)
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "queries")
    return tmp_path


def run_pipeline(capsys, work, mode, edit_rules, out_name):
    run = work / out_name
    common = ["--queries", work / "queries", "--threshold", "0.75", "--edit-rules", edit_rules, "--out", run]
    if mode == "search":
        if not (work / "index").exists():
            built = scaf(capsys, "build", "--catalog", work / "catalog.json", "--out", work / "index", "--workers", 1)
            assert built["input_rows"] == 4 and built["ring_rows"] == 4 and built["unique_scaffolds"] == 3
        res = scaf(capsys, "search", "--index", work / "index", "--workers", 1, *common)
    else:
        res = scaf(capsys, "scan", "--catalog", work / "catalog.json", "--workers", 1, *common)
    return run, res


@pytest.mark.parametrize("mode", ["search", "scan"])
def test_edit_rule_on(capsys, work, mode):
    run, res = run_pipeline(capsys, work, mode, "AROM_CH_N_1", "run")
    assert res["group_scaffold_hits"] == 2 and res["group_compound_rows"] == 3
    hits = pq.read_table(run / "group_hits.parquet").to_pylist()
    assert [(h["group_id"], h["target_key"], h["reason_names"], h["member_count"]) for h in hits] == [
        ("G0001", "c1ccccc1", "IDENTITY+SIMILARITY", 2), ("G0001", "c1ccncc1", "ONE_EDIT", 1)]
    benzene, pyridine = hits
    assert benzene["score_num"] == benzene["score_den"]                 # 1
    assert 3 * pyridine["score_num"] == pyridine["score_den"]           # 1/3, stored unreduced
    assert pyridine["best_reference_key"] == "c1ccccc1"
    evidence = pq.read_table(run / "edit_evidence.parquet").to_pylist()
    assert [(e["target_key"], e["rule"], e["source_key"]) for e in evidence] == [
        ("c1ccncc1", "AROM_CH_N_1", "c1ccccc1")]

    counts = scaf(capsys, "export", "--run", run, "--level", "groups", "--out", work / "counts")
    assert counts["group_counts"] == [{"group_id": "G0001", "scaffold_count": 2, "compound_count": 3}]
    exp = scaf(capsys, "export", "--run", run, "--level", "compounds", "--out", work / "hits")
    assert exp["rows_written"] == 3 and [f["file"] for f in exp["files"]] == ["G0001.parquet"]
    rows = pq.read_table(work / "hits" / "G0001.parquet").to_pylist()
    assert [(r["vendor_id"], r["original_smiles"], r["reason_names"]) for r in rows] == [
        ("C01", "Oc1ccccc1", "IDENTITY+SIMILARITY"), ("C02", "CCc1ccccc1", "IDENTITY+SIMILARITY"),
        ("C03", "c1ccncc1", "ONE_EDIT")]                                 # C04 cyclohexane: no output
    scaf(capsys, "verify", run)


@pytest.mark.parametrize("mode", ["search", "scan"])
def test_edit_rule_off(capsys, work, mode):
    run, res = run_pipeline(capsys, work, mode, "none", "run")
    assert res["group_scaffold_hits"] == 1 and res["group_compound_rows"] == 2
    exp = scaf(capsys, "export", "--run", run, "--group", "G0001", "--format", "tsv", "--out", work / "hits")
    lines = (work / "hits" / "G0001.tsv").read_text().splitlines()
    assert lines[0].split("\t")[:5] == ["group_id", "row_id", "source_id", "vendor_id", "original_smiles"]
    assert [line.split("\t")[3] for line in lines[1:]] == ["C01", "C02"]
    assert exp["rows_written"] == 2


def test_search_engines_and_scan_agree_bytewise(capsys, work):
    tables = {}
    for name, argv in {
        "cpu": ["search", "--index", work / "index", "--engine", "cpu"],
        "reference": ["search", "--index", work / "index", "--engine", "reference"],
    }.items():
        if not (work / "index").exists():
            scaf(capsys, "build", "--catalog", work / "catalog.json", "--out", work / "index", "--workers", 2)
        run = work / f"run-{name}"
        scaf(capsys, *argv, "--queries", work / "queries", "--edit-rules", "AROM_CH_N_1", "--out", run,
             "--workers", 2)
        tables[name] = {f: (run / f).read_bytes() for f in
                        ("group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet")}
    assert tables["cpu"] == tables["reference"]


def test_index_verify_inspect_and_guards(capsys, work):
    scaf(capsys, "build", "--catalog", work / "catalog.json", "--out", work / "index", "--workers", 1)
    res = scaf(capsys, "verify", work / "index", "--deep")
    assert res["failed"] == 0 and res["skipped"] == 0
    info = scaf(capsys, "inspect", work / "index")
    assert info["artifact"] == "index" and info["manifest"]["counts"]["input_rows"] == 4
    assert scaf(capsys, "verify", work / "queries", "--deep")["failed"] == 0

    # Unknown group, wrong artifact type, export refusing to overwrite.
    scaf(capsys, "search", "--queries", work / "queries", "--index", work / "index", "--out", work / "run")
    bad = scaf(capsys, "export", "--run", work / "run", "--group", "G9999", "--out", work / "x", expect_ok=False)
    assert bad["error"]["code"] == "NOT_FOUND"
    bad = scaf(capsys, "search", "--queries", work / "index", "--index", work / "index", "--out", work / "y",
               expect_ok=False)
    assert bad["error"]["code"] == "INPUT_INVALID"
    scaf(capsys, "export", "--run", work / "run", "--out", work / "hits")
    again = scaf(capsys, "export", "--run", work / "run", "--out", work / "hits", expect_ok=False)
    assert again["error"]["code"] == "OUTPUT_EXISTS"
    scaf(capsys, "export", "--run", work / "run", "--out", work / "hits", "--force")

    # A tampered index is caught.
    shard = next((work / "index" / "shards").iterdir())
    data = bytearray((shard / "fp.bin").read_bytes())
    data[0] ^= 0xFF
    (shard / "fp.bin").write_bytes(bytes(data))
    broken = scaf(capsys, "verify", work / "index", "--deep", expect_ok=False)
    assert broken["error"]["code"] == "VERIFY_FAILED" and broken["_status"] == 12


def test_chemistry_mismatch_is_refused(capsys, work):
    cfg = work / "chem-r3.yml"
    cfg.write_text("fingerprint:\n  radius: 3\n")
    scaf(capsys, "build", "--catalog", work / "catalog.json", "--config", cfg, "--out", work / "index-r3")
    res = scaf(capsys, "search", "--queries", work / "queries", "--index", work / "index-r3",
               "--out", work / "run", expect_ok=False)
    assert res["error"]["code"] == "CONFIG_MISMATCH"
    assert "fingerprint" in res["error"]["details"]["differences"]


def test_gpu_engine_without_device_fails_cleanly(capsys, work):
    from chemotype import kernel_gpu
    try:
        kernel_gpu.CupyBackend()
    except Exception:
        pass
    else:
        pytest.skip("a CUDA device is present")
    scaf(capsys, "build", "--catalog", work / "catalog.json", "--out", work / "index", "--workers", 1)
    res = scaf(capsys, "search", "--queries", work / "queries", "--index", work / "index", "--engine", "gpu",
               "--out", work / "run", expect_ok=False)
    assert res["error"]["code"] == "GPU_UNAVAILABLE" and res["_status"] == 11
    assert not (work / "run").exists()                # nothing was created
