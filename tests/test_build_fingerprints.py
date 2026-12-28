"""Catalog fingerprints are computed once per key, including keys that fail."""

import errno
from collections import Counter

import pyarrow.parquet as pq
import pytest

from chemotype import chem, keys, manifest
from helpers import scaf, write_catalog, write_tsv


def _catalog(root, smiles):
    write_tsv(root / "rows.tsv", ["source_id", "vendor_id", "smiles"],
              [["source", f"V{i}", smi] for i, smi in enumerate(smiles)])
    return write_catalog(root / "catalog.json", [{"path": "rows.tsv"}])


def test_build_fingerprints_each_key_once_across_chunks(tmp_path, capsys, monkeypatch):
    chem.self_check()  # Exclude the installation checks from the catalog work.
    unique = ["C" * n for n in range(1, 101)]
    catalog = _catalog(tmp_path, unique * 2)
    calls = Counter()
    original = chem.Chemistry.fingerprint

    def count(self, key):
        calls[key] += 1
        return original(self, key)

    monkeypatch.setattr(chem.Chemistry, "fingerprint", count)
    result = scaf(capsys, "build", "--catalog", catalog, "--chunk-rows", 23,
                  "--workers", 1, "--out", tmp_path / "index")
    assert result["valid_rows"] == 200 and result["unique_scaffolds"] == 100
    assert calls == Counter(unique)


@pytest.mark.parametrize("all_fail", [False, True])
def test_failed_keys_reject_all_members_and_resume(tmp_path, capsys, monkeypatch, all_fail):
    seeds = write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["A", "CCC"], ["B", "c1ccccc1"]])
    queries, index, scan = (tmp_path / name for name in ("queries", "index", "scan"))
    scaf(capsys, "cluster", "--seeds", seeds, "--out", queries)
    catalog = _catalog(tmp_path, ["CCO", "[Na+]", "C1CCCCC1", "CCC",
                                 "CC1CCCCC1", "CCO", "c1ccccc1", "CCC", ""])
    common = ["--catalog", catalog, "--workers", 1, "--chunk-rows", 4]
    calls = Counter()
    original = chem.Chemistry.fingerprint

    def fail_some(self, key):
        calls[key] += 1
        return None if all_fail or key in ("CCO", "C1CCCCC1") else original(self, key)

    def full_disk(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no space for the manifest")

    if not all_fail:  # Force surviving and failed keys to share offsets in one shard.
        monkeypatch.setattr(keys, "shard_of", lambda kind, key: 7)
    monkeypatch.setattr(chem.Chemistry, "fingerprint", fail_some)
    with monkeypatch.context() as interrupted:
        interrupted.setattr(manifest, "publish", full_disk)
        failed = scaf(capsys, "build", *common, "--out", index, expect_ok=False)
    assert failed["error"]["code"] == "IO_ERROR"
    assert not (index / "manifest.json").exists()
    spill_bytes = sum(f.stat().st_size for f in (index / "spill").iterdir())
    first = {p.name: p.read_bytes() for p in (index / "rejected").glob("*.parquet")}
    result = scaf(capsys, "build", *common, "--out", index)
    assert result["resumed"] and result["tasks_reused"] == 3 + keys.N_SHARDS
    assert result["temp_disk_high_water_bytes"] == spill_bytes
    assert not (index / "spill").exists()
    assert calls == Counter(["CCO", "C1CCCCC1", "CCC", "c1ccccc1"])
    assert result["nonempty_shards"] == (0 if all_fail else 1)
    assert result["unique_scaffolds"] == (0 if all_fail else 2)
    assert result["rejected_by_reason"]["COMPUTE_ERROR"] == (7 if all_fail else 4)
    assert first == {p.name: p.read_bytes() for p in (index / "rejected").glob("*.parquet")}
    assert scaf(capsys, "verify", index, "--deep")["failed"] == 0

    scanned = scaf(capsys, "scan", *common, "--queries", queries, "--out", scan)
    for field in ("ring_rows", "acyclic_rows", "rejected_rows", "rejected_by_reason"):
        assert result[field] == scanned[field]
    for name in first:
        assert pq.read_table(index / "rejected" / name).equals(pq.read_table(scan / "rejected" / name))
    searched = scaf(capsys, "search", "--queries", queries, "--index", index,
                    "--workers", 1, "--out", tmp_path / "search")
    assert searched["group_compound_rows"] == scanned["group_compound_rows"] == (0 if all_fail else 3)
