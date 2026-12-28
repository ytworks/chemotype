"""64-bit offsets must survive sorting, merging and expanding hits."""

import mmap
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chemotype import export, index_build, keys, runs
from helpers import scaf, write_catalog, write_tsv


@pytest.mark.skipif(sys.maxsize < 2**32, reason="requires 64-bit address space")
def test_key_past_two_gib():
    # Reserve virtual address space, touching only the last page. A single small
    # key at this offset would wrap if any intermediate used signed 32-bit offsets.
    offset = 2**31 + 1
    data = mmap.mmap(-1, offset + 3)
    data[offset:] = b"CCO"
    offsets = np.array([0, 2**30, offset, offset + 3], dtype=np.int64)
    for schema, name in [(index_build.SPILL_SCHEMA, "key"), (runs.PART_SCHEMA, "target_key"),
                         (runs.EDIT_PART_SCHEMA, "target_key")]:
        dtype = schema.field(name).type
        assert dtype == pa.large_binary()
        column = pa.Array.from_buffers(dtype, 3, [None, pa.py_buffer(offsets), pa.py_buffer(data)])
        assert column.take([2]).cast(pa.large_string()).to_pylist() == ["CCO"]
        del column
    data.close()


def test_large_key_types_through_both_paths(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(keys, "shard_of", lambda kind, key: 7)
    monkeypatch.setattr(export, "FEW_SCAFFOLDS", 0)  # exercise bulk scan key lookup
    q, index = tmp_path / "q", tmp_path / "index"
    seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["s", "c1ccccc1"]])
    write_tsv(tmp_path / "data.tsv", ["source_id", "vendor_id", "smiles"],
              [["x", str(i), smi] for i, smi in enumerate(["c1ccncc1", "Cc1ccccc1"] * 2)])
    catalog = write_catalog(tmp_path / "catalog.json", ["data.tsv"])
    scaf(capsys, "cluster", "--seeds", seeds, "--out", q)
    scaf(capsys, "build", "--catalog", catalog, "--out", index, "--chunk-rows", 1, "--workers", 1)
    assert pa.ipc.open_file(index / "shards/07/dict.arrow").schema.field("key").type == pa.large_string()
    outputs = []
    for mode in ("search", "scan"):
        args = ["--index", index] if mode == "search" else ["--catalog", catalog, "--chunk-rows", 1]
        run, out = tmp_path / mode, tmp_path / f"export-{mode}"
        scaf(capsys, mode, "--queries", q, *args, "--edit-rules", "AROM_CH_N_1", "--workers", 1, "--out", run)
        if mode == "scan":
            assert runs.HitIndex(run).key.type == pa.large_string()
        for file, key in [(runs.GROUP_HITS, "best_reference_key"), (runs.EDIT_EVIDENCE, "source_key")]:
            table = pq.read_table(run / file)
            assert table.num_rows and table[key].type == table["target_key"].type == pa.large_string()
        counts = scaf(capsys, "export", "--run", run, "--level", "groups", "--out", tmp_path / f"counts-{mode}")
        assert counts["compound_rows"] == 4
        scaf(capsys, "export", "--run", run, "--level", "compounds", "--out", out)
        expanded = pq.read_table(out / "G0001.parquet")
        assert expanded["target_key"].type == expanded["best_reference_key"].type == pa.large_string()
        outputs.append(expanded)
    assert outputs[0].equals(outputs[1])
