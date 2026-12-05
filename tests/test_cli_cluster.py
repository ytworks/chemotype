import json

import pyarrow.parquet as pq
import pytest

from chemotype import cli
from chemotype.errors import ERROR_CODES
from helpers import scaf, write_tsv


def test_describe_lists_every_command_and_error_code(capsys):
    res = scaf(capsys, "describe")
    names = [c["name"] for c in res["commands"]]
    assert names == ["cluster", "build", "search", "scan", "export", "verify", "inspect", "doctor", "init",
                     "describe"]
    assert set(res["error_codes"]) == set(ERROR_CODES)
    assert res["reasons"]["bits"] == {"IDENTITY": 1, "SIMILARITY": 2, "ONE_EDIT": 4}


def test_usage_errors_are_json(capsys):
    for argv in ([], ["nope"], ["cluster"], ["cluster", "--seeds"]):
        capsys.readouterr()
        status = cli.main(argv)
        result = json.loads(capsys.readouterr().out)
        assert status == 2 and result["error"]["code"] == "USAGE"


def test_init_writes_templates_and_refuses_overwrite(capsys, tmp_path):
    res = scaf(capsys, "init", "--out", tmp_path / "cfg")
    assert res["files"] == ["catalog.json", "chem.yml", "run.yml"]
    again = scaf(capsys, "init", "--out", tmp_path / "cfg", expect_ok=False)
    assert again["error"]["code"] == "OUTPUT_EXISTS" and again["_status"] == 9
    scaf(capsys, "init", "--out", tmp_path / "cfg", "--force")
    # The templates are valid configs.
    seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "Cc1ccccc1"]])
    scaf(capsys, "cluster", "--seeds", seeds, "--config", tmp_path / "cfg" / "chem.yml", "--out", tmp_path / "q")


def test_cluster_outputs(capsys, tmp_path):
    seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [
        ["S1", "Cc1ccccc1"], ["S2", "Oc1ccccc1"], ["S3", "CCO"], ["S4", "c1cc"], ["S5", ""],
        ["S6", "[Na+]"], ["S7", "c1ccc2ccccc2c1"],
    ])
    res = scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q")
    assert res["seed_rows"] == 7 and res["valid_seeds"] == 4 and res["rejected_seeds"] == 3
    assert res["rejected_by_reason"]["PARSE_ERROR"] == 1
    assert res["rejected_by_reason"]["EMPTY"] == 1
    assert res["rejected_by_reason"]["OUT_OF_SCOPE"] == 1
    assert res["reference_scaffolds"] == 3 and res["groups"] == 3
    members = pq.read_table(tmp_path / "q" / "query_members.parquet").to_pylist()
    # Groups are numbered by center (kind, key): ACYCLIC first, then RING keys in byte order.
    assert [(m["group_id"], m["seed_id"], m["reference_key"]) for m in members] == [
        ("G0001", "S3", "CCO"), ("G0002", "S7", "c1ccc2ccccc2c1"),
        ("G0003", "S1", "c1ccccc1"), ("G0003", "S2", "c1ccccc1")]
    rejected = pq.read_table(tmp_path / "q" / "rejected.parquet").to_pylist()
    assert [(r["seed_id"], r["error"]) for r in rejected] == [
        ("S4", "PARSE_ERROR"), ("S5", "EMPTY"), ("S6", "OUT_OF_SCOPE")]

    # Published output is not overwritten silently.
    again = scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q", expect_ok=False)
    assert again["error"]["code"] == "OUTPUT_EXISTS"
    forced = scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q", "--force")
    assert forced["queries_digest"] == res["queries_digest"]


def test_cluster_is_independent_of_seed_order(capsys, tmp_path):
    rows = [["A", "c1ccc2ccccc2c1"], ["B", "c1ccc2ncccc2c1"], ["C", "c1ccc2[nH]ccc2c1"], ["D", "CCCC"],
            ["E", "c1ccccc1"], ["F", "C1CCCCC1"], ["G", "c1ccc2occc2c1"]]
    a = scaf(capsys, "cluster", "--seeds", write_tsv(tmp_path / "a.tsv", ["seed_id", "smiles"], rows),
             "--out", tmp_path / "qa")
    b = scaf(capsys, "cluster", "--seeds", write_tsv(tmp_path / "b.tsv", ["seed_id", "smiles"], rows[::-1]),
             "--out", tmp_path / "qb")
    assert a["queries_digest"] == b["queries_digest"]
    assert (tmp_path / "qa" / "query_scaffolds.parquet").read_bytes() == \
        (tmp_path / "qb" / "query_scaffolds.parquet").read_bytes()


@pytest.mark.parametrize("rows,code", [
    ([["S1", "CCO"], ["S1", "CCC"]], "INPUT_INVALID"),
    ([["", "CCO"]], "INPUT_INVALID"),
    ([["S1", "c1cc"], ["S2", "[Na+]"]], "NO_VALID_REFERENCES"),
])
def test_cluster_input_errors(capsys, tmp_path, rows, code):
    seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], rows)
    res = scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q", expect_ok=False)
    assert res["error"]["code"] == code and res["_status"] == ERROR_CODES[code][0]


def test_cluster_missing_column_and_bad_config(capsys, tmp_path):
    seeds = write_tsv(tmp_path / "seeds.tsv", ["id", "smiles"], [["S1", "CCO"]])
    res = scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q", expect_ok=False)
    assert res["error"]["code"] == "INPUT_INVALID"
    assert res["error"]["details"]["available_columns"] == ["id", "smiles"]

    good = write_tsv(tmp_path / "good.tsv", ["seed_id", "smiles"], [["S1", "CCO"]])
    cfg = tmp_path / "chem.yml"
    cfg.write_text("cluster_threshold: 0.65\n")  # unquoted float
    res = scaf(capsys, "cluster", "--seeds", good, "--config", cfg, "--out", tmp_path / "q2", expect_ok=False)
    assert res["error"]["code"] == "CONFIG_INVALID" and "quote" in res["error"]["hint"].lower()
    cfg.write_text('rdkit_version: "1999.01.1"\n')
    res = scaf(capsys, "cluster", "--seeds", good, "--config", cfg, "--out", tmp_path / "q3", expect_ok=False)
    assert res["error"]["code"] == "CONFIG_MISMATCH"
    cfg.write_text("threshold: '0.5'\n")
    res = scaf(capsys, "cluster", "--seeds", good, "--config", cfg, "--out", tmp_path / "q4", expect_ok=False)
    assert res["error"]["code"] == "CONFIG_INVALID"
    res = scaf(capsys, "cluster", "--seeds", tmp_path / "missing.tsv", "--out", tmp_path / "q5", expect_ok=False)
    assert res["error"]["code"] == "NOT_FOUND"
