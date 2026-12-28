"""TSV fields are literal UTF-8. Only tabs and line breaks are structural."""

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chemotype import export
from helpers import scaf, write_catalog, write_tsv


def test_literal_quotes_across_batches():
    # A quote after the first batch must not duplicate earlier output.
    values = ["plain"] * 16384 + ['a"b', None, '""']
    table = pa.table({"value": values, "score": [1.0] * len(values)})
    buf = io.BytesIO()
    export._write_tsv(table, buf)
    assert buf.getvalue() == b'plain\t1\n' * 16384 + b'a"b\t1\n\t1\n""\t1\n'


@pytest.fixture
def queries(tmp_path, capsys):
    seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["s", "CCC"]])
    scaf(capsys, "cluster", "--seeds", seeds, "--out", tmp_path / "q")
    return tmp_path / "q"


@pytest.mark.parametrize("mode", ["search", "scan"])
def test_literal_identifiers_in_split_export(capsys, tmp_path, queries, mode):
    rows = [['供給元"A"', 'a"b', "CCC"], ["s", '"quoted"', "CCC"], ['""', r'\"', "CCC"]]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    catalog = write_catalog(tmp_path / "catalog.json", ["ext.tsv"])
    args = ["--catalog", catalog]
    if mode == "search":
        scaf(capsys, "build", *args, "--out", tmp_path / "index", "--workers", 1)
        args = ["--index", tmp_path / "index"]
    run, out = tmp_path / "run", tmp_path / "out"
    scaf(capsys, mode, *args, "--queries", queries, "--out", run, "--workers", 1)
    counts = scaf(capsys, "export", "--run", run, "--level", "groups", "--out", tmp_path / "counts")
    assert counts["compound_rows"] == len(rows)
    result = scaf(capsys, "export", "--run", run, "--format", "tsv", "--part-rows", 2, "--out", out)
    assert [f["rows"] for f in result["files"]] == [2, 1]
    written = []
    for f in result["files"]:
        header, *lines = (out / f["file"]).read_text(encoding="utf-8").splitlines()
        assert header.split("\t") == export.COMPOUND_SCHEMA.names
        written.extend(line.split("\t")[2:5] for line in lines)
    assert written == rows


@pytest.mark.parametrize("bad", ["\t", "\r", "\n", '"\t', '"\r', '"\n'])
def test_delimiter_refusal_preserves_previous_export(capsys, tmp_path, queries, bad):
    pq.write_table(pa.table({"source_id": ["s"], "vendor_id": ["A" + bad + "B"], "smiles": ["CCC"]}),
                   tmp_path / "ext.parquet")
    catalog = write_catalog(tmp_path / "catalog.json", ["ext.parquet"])
    run, out = tmp_path / "run", tmp_path / "out"
    scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--out", run, "--workers", 1)
    args = ["export", "--run", run, "--out", out, "--format", "tsv"]
    scaf(capsys, *args, "--level", "groups")
    previous = {p.name: p.read_bytes() for p in out.iterdir()}
    result = scaf(capsys, *args, "--force", expect_ok=False)
    assert result["_status"] == 3 and result["error"]["code"] == "INPUT_INVALID"
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous
