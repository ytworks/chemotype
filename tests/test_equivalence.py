"""search (cpu) == search (reference) == scan (inverted / block), on generated molecules.

Also covers mixed input formats, chunk boundaries, parallel workers, interruption
and resume, and changed inputs.
"""

import gzip
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import molgen
from chemotype import parallel
from helpers import scaf, write_catalog, write_tsv

RESULT_TABLES = ("group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet")
N_EXTERNAL = 2600


def comparable(run):
    """Run tables without the columns that legitimately differ between modes."""
    out = {}
    for name in RESULT_TABLES:
        table = pq.read_table(run / name)
        keep = [c for c in table.column_names if c not in ("run_id", "shard_id", "local_id")]
        out[name] = table.select(keep).to_pylist()
    return out


def exported(capsys, run, out):
    scaf(capsys, "export", "--run", run, "--level", "compounds", "--out", out)
    rows = {}
    for path in sorted(out.glob("G*.parquet")):
        rows[path.name] = pq.read_table(path).to_pylist()
    return rows


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Seeds, and an external catalog split over plain TSV, gzip TSV and Parquet."""
    root = tmp_path_factory.mktemp("world")
    seeds = [[f"S{i:04d}", smi] for i, smi in enumerate(molgen.molecules(11, 160))]
    write_tsv(root / "seeds.tsv", ["seed_id", "smiles"], seeds)
    ext = molgen.molecules(23, N_EXTERNAL)
    ext[5:5] = [s[1] for s in seeds[:40]]          # some externals equal reference compounds
    ext += ext[100:160]                              # repeated rows stay separate catalog rows
    rows = [[f"V{i % 900:04d}", smi] for i, smi in enumerate(ext)]   # vendor ids repeat
    third = len(rows) // 3
    write_tsv(root / "a.tsv", ["vendor_id", "smiles"], rows[:third])
    with gzip.open(root / "b.tsv.gz", "wt", encoding="utf-8") as f:
        f.write("smiles\tvendor_id\tsource_id\n")
        f.writelines(f"{smi}\t{vid}\tgz\n" for vid, smi in rows[third:2 * third])
    pq.write_table(pa.table({"vendor_id": [r[0] for r in rows[2 * third:]],
                             "smiles": [r[1] for r in rows[2 * third:]],
                             "source_id": ["pq"] * (len(rows) - 2 * third)}),
                   root / "c.parquet", row_group_size=300)
    write_catalog(root / "catalog.json", [{"path": "a.tsv", "source_id": "plain"},
                                          {"path": "b.tsv.gz"}, {"path": "c.parquet"}])
    return root, len(rows)


@pytest.fixture(scope="module")
def built(world, tmp_path_factory):
    import json
    from chemotype import cli
    root, n_rows = world
    work = tmp_path_factory.mktemp("built")

    def run(*argv):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            status = cli.main(["--quiet", *map(str, argv)])
        result = json.loads(buf.getvalue())
        assert status == 0, result
        return result

    clustered = run("cluster", "--seeds", root / "seeds.tsv", "--out", work / "queries")
    index = run("build", "--catalog", root / "catalog.json", "--out", work / "index",
                "--chunk-rows", 211, "--workers", 3)
    return root, work, n_rows, clustered, index


def test_build_accounts_for_every_row(capsys, built):
    root, work, n_rows, clustered, index = built
    assert clustered["groups"] > 20 and clustered["rejected_seeds"] > 0
    assert index["input_rows"] == n_rows
    assert index["ring_rows"] + index["acyclic_rows"] + index["rejected_rows"] == n_rows
    assert index["rejected_rows"] > 0 and index["acyclic_rows"] > 0
    assert index["unique_scaffolds"] < index["valid_rows"]
    assert all(index["rejected_by_reason"][r] > 0 for r in
               ("EMPTY", "PARSE_ERROR", "SANITIZE_ERROR", "OUT_OF_SCOPE"))
    res = scaf(capsys, "verify", work / "index", "--deep")
    assert res["failed"] == 0 and res["skipped"] == 0


@pytest.mark.parametrize("threshold,rules", [("0.75", "AROM_CH_N_1"), ("0.75", "none"),
                                             ("0.4", "AROM_CH_N_1"), ("1", "AROM_CH_N_1")])
def test_all_paths_agree(capsys, built, tmp_path, threshold, rules):
    root, work, n_rows, _, _ = built
    common = ["--queries", work / "queries", "--threshold", threshold, "--edit-rules", rules]
    runs = {
        "cpu": scaf(capsys, "search", "--index", work / "index", "--engine", "cpu", "--workers", 3,
                    *common, "--out", tmp_path / "cpu"),
        "reference": scaf(capsys, "search", "--index", work / "index", "--engine", "reference",
                          "--workers", 3, *common, "--out", tmp_path / "reference"),
        "inverted": scaf(capsys, "scan", "--catalog", root / "catalog.json", "--strategy", "inverted",
                         "--chunk-rows", 173, "--workers", 3, *common, "--out", tmp_path / "inverted"),
        "block": scaf(capsys, "scan", "--catalog", root / "catalog.json", "--strategy", "block",
                      "--chunk-rows", 500, "--workers", 1, *common, "--out", tmp_path / "block"),
        "auto": scaf(capsys, "scan", "--catalog", root / "catalog.json", "--strategy", "auto",
                     "--chunk-rows", 97, "--workers", 2, *common, "--out", tmp_path / "auto"),
    }
    oracle = comparable(tmp_path / "reference")
    assert len(oracle["group_hits.parquet"]) > 50
    for name in ("cpu", "inverted", "block", "auto"):
        assert comparable(tmp_path / name) == oracle, name
    # search engines also agree on every byte, ids included.
    for table in RESULT_TABLES:
        assert (tmp_path / "cpu" / table).read_bytes() == (tmp_path / "reference" / table).read_bytes()
    # A row may belong to several groups, and expansion is identical row for row.
    want = exported(capsys, tmp_path / "reference", tmp_path / "x-reference")
    all_rows = [r["row_id"] for rows in want.values() for r in rows]
    if threshold == "0.4":
        assert len(set(all_rows)) < len(all_rows)
    assert len(all_rows) == runs["reference"]["group_compound_rows"]
    for name in ("cpu", "inverted", "auto"):
        assert exported(capsys, tmp_path / name, tmp_path / f"x-{name}") == want, name
        assert runs[name]["group_compound_rows"] == runs["reference"]["group_compound_rows"]
    for name in runs:
        assert scaf(capsys, "verify", tmp_path / name)["failed"] == 0
    assert runs["inverted"]["keys_via_block_matching"] == 0
    assert runs["block"]["keys_via_inverted_index"] == 0
    if rules == "none":
        assert runs["cpu"]["hits_by_reason"]["ONE_EDIT"] == 0
    elif threshold == "0.75":
        assert runs["cpu"]["edit_only_hits"] > 0 and runs["cpu"]["hits_by_reason"]["IDENTITY"] > 0


def test_scan_cache_and_pruning_are_reported(capsys, built, tmp_path):
    root, work, _, _, _ = built
    res = scaf(capsys, "scan", "--queries", work / "queries", "--catalog", root / "catalog.json",
               "--strategy", "inverted", "--chunk-rows", 150, "--workers", 1, "--out", tmp_path / "run")
    assert res["cache_hit_rate"] > 0.15           # scaffolds repeat across chunks
    assert res["pairs_scored"] < res["scaffold_lookups"] * res["reference_scaffolds"] / 4


def test_shard_routing_never_decides_equality(capsys, built, tmp_path, monkeypatch):
    """With every key forced into one shard (all hashes equal) results must not change."""
    from chemotype import keys
    root, work, _, _, _ = built
    monkeypatch.setattr(keys, "shard_of", lambda kind, key: 7)
    scaf(capsys, "build", "--catalog", root / "catalog.json", "--out", tmp_path / "index",
         "--chunk-rows", 400, "--workers", 1)
    scaf(capsys, "search", "--queries", work / "queries", "--index", tmp_path / "index",
         "--edit-rules", "AROM_CH_N_1", "--workers", 1, "--out", tmp_path / "one-shard")
    monkeypatch.undo()
    scaf(capsys, "search", "--queries", work / "queries", "--index", work / "index",
         "--edit-rules", "AROM_CH_N_1", "--workers", 1, "--out", tmp_path / "normal")
    assert comparable(tmp_path / "one-shard") == comparable(tmp_path / "normal")


def test_equal_fingerprints_are_not_identity(capsys, tmp_path):
    """Decane and undecane have the same radius-2 bit fingerprint but different keys."""
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "CCCCCCCCCC"]])
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"],
              [["x", "same", "CCCCCCCCCC"], ["x", "longer", "CCCCCCCCCCC"]])
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "index", "--workers", 1)
    scaf(capsys, "search", "--queries", tmp_path / "q", "--index", tmp_path / "index", "--threshold", "1",
         "--workers", 1, "--out", tmp_path / "search")
    scaf(capsys, "scan", "--queries", tmp_path / "q", "--catalog", tmp_path / "catalog.json",
         "--threshold", "1", "--workers", 1, "--out", tmp_path / "scan")
    for run in ("search", "scan"):
        hits = pq.read_table(tmp_path / run / "group_hits.parquet").to_pylist()
        assert [(h["target_key"], h["reason_names"], h["score_num"] == h["score_den"]) for h in hits] == [
            ("CCCCCCCCCC", "IDENTITY+SIMILARITY", True), ("CCCCCCCCCCC", "SIMILARITY", True)]


@pytest.mark.parametrize("command", ["build", "search", "scan"])
def test_interrupt_and_resume_equals_an_uninterrupted_run(capsys, built, tmp_path, monkeypatch, command):
    root, work, _, _, _ = built

    def argv(out):
        if command == "build":
            return ["build", "--catalog", root / "catalog.json", "--chunk-rows", 300, "--workers", 1, "--out", out]
        if command == "search":
            return ["search", "--queries", work / "queries", "--index", work / "index",
                    "--edit-rules", "AROM_CH_N_1", "--workers", 1, "--out", out]
        return ["scan", "--queries", work / "queries", "--catalog", root / "catalog.json",
                "--edit-rules", "AROM_CH_N_1", "--chunk-rows", 300, "--workers", 1, "--out", out]

    clean = scaf(capsys, *argv(tmp_path / "clean"))
    assert clean["resumed"] is False and clean["tasks_reused"] == 0

    monkeypatch.setenv(parallel.FAULT_ENV, "4")
    failed = scaf(capsys, *argv(tmp_path / "broken"), expect_ok=False)
    assert failed["error"]["code"] == "INTERNAL"
    assert not (tmp_path / "broken" / "manifest.json").exists()     # never published half-done
    info = scaf(capsys, "inspect", tmp_path / "broken")
    assert info["published"] is False and info["tasks_finished"] == 4
    unusable = scaf(capsys, "verify", tmp_path / "broken", expect_ok=False)
    assert unusable["error"]["code"] == "INDEX_CORRUPT"
    monkeypatch.delenv(parallel.FAULT_ENV)

    resumed = scaf(capsys, *argv(tmp_path / "broken"))
    assert resumed["resumed"] is True and resumed["tasks_reused"] == 4

    def tree(root_dir):
        return {str(p.relative_to(root_dir)): p.read_bytes() for p in sorted(root_dir.rglob("*"))
                if p.is_file() and "_tasks" not in p.parts}
    a, b = tree(tmp_path / "clean"), tree(tmp_path / "broken")
    assert a.keys() == b.keys()
    assert [k for k in a if a[k] != b[k]] == []


def test_resume_refuses_changed_input_or_settings(capsys, tmp_path, monkeypatch):
    rows = [["x", f"V{i}", smi] for i, smi in enumerate(molgen.molecules(3, 400))]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    argv = ["build", "--catalog", tmp_path / "catalog.json", "--chunk-rows", 50, "--workers", 1,
            "--out", tmp_path / "index"]
    monkeypatch.setenv(parallel.FAULT_ENV, "2")
    scaf(capsys, *argv, expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)

    other = scaf(capsys, *argv[:-2], "--chunk-rows", 60, "--out", tmp_path / "index", expect_ok=False)
    assert other["error"]["code"] == "OUTPUT_EXISTS"
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows[:-1] + [["x", "V", "CCO"]])
    changed = scaf(capsys, *argv, expect_ok=False)
    assert changed["error"]["code"] == "CHECKSUM_CHANGED" and changed["_status"] == 6
    assert scaf(capsys, *argv, "--force")["resumed"] is False


def test_force_never_deletes_foreign_directories(capsys, tmp_path):
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "CCO"]])
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "notes.txt").write_text("keep me")
    res = scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", precious, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and (precious / "notes.txt").read_text() == "keep me"
    res = scaf(capsys, "export", "--run", precious, "--out", precious, expect_ok=False)
    assert res["error"]["code"] == "INDEX_CORRUPT"


def test_many_rows_per_scaffold_are_all_exported_in_parts(capsys, tmp_path):
    import os
    n = int(os.environ.get("SCAF_TEST_BIG_ROWS", "30000"))
    tails = molgen.TAILS
    with open(tmp_path / "ext.tsv", "w") as f:
        f.write("source_id\tvendor_id\tsmiles\n")
        for i in range(n):
            f.write(f"big\tB{i}\tc1ccc({tails[i % len(tails)]})cc1\n")
        f.write("big\tother\tC1CCCCC1\n")
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "Cc1ccccc1"]])
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    built = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "index",
                 "--chunk-rows", 7000, "--workers", 2)
    assert built["unique_scaffolds"] == 2 and built["input_rows"] == n + 1
    for mode, argv in (("search", ["--index", tmp_path / "index"]),
                       ("scan", ["--catalog", tmp_path / "catalog.json", "--chunk-rows", 7000])):
        run = tmp_path / mode
        res = scaf(capsys, mode, "--queries", tmp_path / "q", *argv, "--workers", 2, "--out", run)
        assert res["group_scaffold_hits"] == 1 and res["group_compound_rows"] == n
        exp = scaf(capsys, "export", "--run", run, "--out", tmp_path / f"x-{mode}", "--part-rows", 8000)
        assert exp["rows_written"] == n
        assert [f["file"] for f in exp["files"]] == [f"G0001.part-{i:05d}.parquet" for i in range(-(-n // 8000))]
        assert all(f["rows"] <= 8000 for f in exp["files"])
        ids = []
        for f in exp["files"]:
            ids += pq.read_table(tmp_path / f"x-{mode}" / f["file"], columns=["row_id"])["row_id"].to_pylist()
        assert ids == list(range(n))                 # every row, once, in row order


def test_export_and_verify_do_not_hold_every_shard_open(capsys, built, tmp_path):
    """A run whose hits span many shards must work under a small file-descriptor limit."""
    import resource
    root, work, _, _, _ = built
    scaf(capsys, "search", "--queries", work / "queries", "--index", work / "index", "--threshold", "0.4",
         "--workers", 1, "--out", tmp_path / "run")
    shards = set(pq.read_table(tmp_path / "run" / "group_hits.parquet")["shard_id"].to_pylist())
    assert len(shards) > 100
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (96, hard))
    try:
        exp = scaf(capsys, "export", "--run", tmp_path / "run", "--out", tmp_path / "hits")
        ver = scaf(capsys, "verify", tmp_path / "run")
        deep = scaf(capsys, "verify", work / "index", "--deep")
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert exp["rows_written"] == exp["compound_rows"] > 0
    assert ver["failed"] == 0 and ver["skipped"] == 0 and deep["failed"] == 0


def test_automatic_chunk_size_survives_resume_with_other_worker_count(capsys, tmp_path, monkeypatch):
    rows = [["x", f"V{i}", smi] for i, smi in enumerate(molgen.molecules(8, 30000))]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    argv = ["build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "index"]
    monkeypatch.setenv(parallel.FAULT_ENV, "2")
    scaf(capsys, *argv, "--workers", 1, expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)
    # One worker sized the chunks at 7500 rows; two workers alone would pick 5000.
    res = scaf(capsys, *argv, "--workers", 2)
    assert res["resumed"] is True and res["tasks_reused"] == 2 and res["chunk_rows"] == 7500
    assert res["input_rows"] == 30000
    assert scaf(capsys, "verify", tmp_path / "index", "--deep")["failed"] == 0


def test_uint64_row_ids(capsys, tmp_path, monkeypatch):
    """Catalogs beyond the uint32 range switch the member arrays to uint64 (forced here)."""
    from chemotype import index_build
    monkeypatch.setattr(index_build, "UINT32_ROWS", 10)
    rows = [["x", f"V{i}", smi] for i, smi in enumerate(molgen.molecules(31, 600))]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"],
              [[f"S{i}", smi] for i, smi in enumerate(molgen.molecules(32, 60))])
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--chunk-rows", 100, "--workers", 1,
         "--out", tmp_path / "index")
    info = scaf(capsys, "inspect", tmp_path / "index")
    assert info["manifest"]["row_id_dtype"] == "uint64"
    shard = next(p for p in (tmp_path / "index" / "shards").iterdir())
    n_rows = pa.ipc.open_file(shard / "dict.arrow").read_all()["member_count"].to_numpy().sum()
    assert (shard / "members.bin").stat().st_size == 8 * n_rows
    assert scaf(capsys, "verify", tmp_path / "index", "--deep")["failed"] == 0
    common = ["--queries", tmp_path / "q", "--threshold", "0.5", "--workers", 1]
    scaf(capsys, "search", "--index", tmp_path / "index", *common, "--out", tmp_path / "search")
    scaf(capsys, "scan", "--catalog", tmp_path / "catalog.json", *common, "--out", tmp_path / "scan")
    assert comparable(tmp_path / "search") == comparable(tmp_path / "scan")
    assert exported(capsys, tmp_path / "search", tmp_path / "xs") == exported(capsys, tmp_path / "scan", tmp_path / "xc")
    assert scaf(capsys, "verify", tmp_path / "search")["failed"] == 0


@pytest.mark.parametrize("threshold,rules", [("0.75", "AROM_CH_N_1"), ("0.4", "none"), ("1", "AROM_CH_N_1")])
def test_gpu_engine_is_bytewise_equal_to_cpu(capsys, built, tmp_path, threshold, rules):
    from chemotype import kernel_gpu
    from chemotype.errors import ScafError
    try:
        kernel_gpu.CupyBackend()
    except ScafError:
        pytest.skip("no CUDA device / CuPy")
    root, work, _, _, _ = built
    common = ["--queries", work / "queries", "--index", work / "index", "--threshold", threshold,
              "--edit-rules", rules]
    scaf(capsys, "search", *common, "--engine", "cpu", "--workers", 1, "--out", tmp_path / "cpu")
    gpu = scaf(capsys, "search", *common, "--engine", "gpu", "--out", tmp_path / "gpu")
    assert gpu["engine"] == "gpu" and gpu["gpu_blocks_on_cpu"] == 0 and gpu["group_scaffold_hits"] > 50
    for table in RESULT_TABLES:
        assert (tmp_path / "gpu" / table).read_bytes() == (tmp_path / "cpu" / table).read_bytes(), table
    assert scaf(capsys, "verify", tmp_path / "gpu")["failed"] == 0


def test_two_gpus_and_auto_engine(capsys, built, tmp_path):
    from chemotype import gpuinfo
    from chemotype.errors import ScafError
    try:
        idle = gpuinfo.select_devices("auto", 2)
    except ScafError:
        pytest.skip("no idle CUDA device")
    if len(idle) < 2:
        pytest.skip("fewer than two idle CUDA devices")
    root, work, _, _, _ = built
    common = ["--queries", work / "queries", "--index", work / "index", "--edit-rules", "AROM_CH_N_1"]
    scaf(capsys, "search", *common, "--engine", "cpu", "--workers", 2, "--out", tmp_path / "cpu")
    two = scaf(capsys, "search", *common, "--engine", "gpu", "--gpu-count", 2, "--out", tmp_path / "gpu2")
    assert two["gpu_devices"] == idle and two["workers"] == 2 and two["gpu_memory_pool_mb"] is not None
    named = scaf(capsys, "search", *common, "--engine", "gpu", "--gpu-devices", f"{idle[1]}",
                 "--out", tmp_path / "gpu1")
    assert named["gpu_devices"] == [idle[1]]
    for run in ("gpu2", "gpu1"):
        for table in RESULT_TABLES:
            assert (tmp_path / run / table).read_bytes() == (tmp_path / "cpu" / table).read_bytes(), (run, table)
    # A small job: auto estimates that the CPU finishes first and says why.
    auto = scaf(capsys, "search", *common, "--engine", "auto", "--out", tmp_path / "auto")
    assert auto["engine"] == "cpu" and "estimated" in auto["engine_reason"]
    # A run interrupted on one engine can be finished on another.
    import os
    os.environ[parallel.FAULT_ENV] = "3"
    try:
        scaf(capsys, "search", *common, "--engine", "cpu", "--workers", 1, "--out", tmp_path / "mixed", expect_ok=False)
    finally:
        del os.environ[parallel.FAULT_ENV]
    mixed = scaf(capsys, "search", *common, "--engine", "gpu", "--out", tmp_path / "mixed")
    assert mixed["resumed"] is True and mixed["tasks_reused"] == 3
    for table in RESULT_TABLES:
        assert (tmp_path / "mixed" / table).read_bytes() == (tmp_path / "cpu" / table).read_bytes()
