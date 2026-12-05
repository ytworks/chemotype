"""Regression tests for the findings of the first review of this tool.

Each test reproduces the reviewer's scenario and asserts the corrected behaviour.
"""

import gzip
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import molgen
from chemotype import chem, export, gpuinfo, io_tables, manifest, parallel, search
from chemotype.errors import ScafError
from helpers import scaf, write_catalog, write_tsv

SEEDS = [["S1", "Cc1ccccc1"], ["S2", "CCO"], ["S3", "c1ccc2ccccc2c1"]]


@pytest.fixture()
def queries(tmp_path, capsys):
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], SEEDS)
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    return tmp_path / "q"


def simple_catalog(tmp_path, rows=None, name="ext.tsv", **file_options):
    rows = rows or [["x", f"V{i}", smi] for i, smi in enumerate(["Oc1ccccc1", "CCc1ccccc1", "CCO", "c1ccncc1"])]
    write_tsv(tmp_path / name, ["source_id", "vendor_id", "smiles"], rows)
    write_catalog(tmp_path / "catalog.json", [{"path": name, **file_options}])
    return tmp_path / "catalog.json"


# ---- 1. --force must not delete what scaf did not create --------------------------------------

@pytest.mark.parametrize("manifest_text", ["{}", '{"artifact": "index", "format_version": 1}', "not json",
                                           '{"tool": "other", "artifact": "index"}'])
def test_force_refuses_another_tools_directory(capsys, tmp_path, manifest_text):
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], SEEDS)
    victim = tmp_path / "other-tool"
    (victim / "data").mkdir(parents=True)
    (victim / "manifest.json").write_text(manifest_text)
    (victim / "data" / "results.bin").write_bytes(b"precious")
    (victim / "notes.txt").write_text("keep me")
    res = scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", victim, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS"
    assert (victim / "data" / "results.bin").read_bytes() == b"precious"
    assert (victim / "notes.txt").read_text() == "keep me" and (victim / "manifest.json").read_text() == manifest_text
    # Reading it as an artifact is refused as well.
    res = scaf(capsys, "inspect", victim, expect_ok=False) if manifest_text != "not json" else None
    assert res is None or res["error"]["code"] in ("INPUT_INVALID", "INDEX_CORRUPT")


def test_force_refuses_a_scaf_directory_that_holds_foreign_files(capsys, tmp_path, queries):
    (queries / "my-notes.txt").write_text("written by hand")
    res = scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", queries, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and res["error"]["details"]["foreign_entries"] == ["my-notes.txt"]
    assert (queries / "my-notes.txt").read_text() == "written by hand" and (queries / "manifest.json").exists()
    (queries / "my-notes.txt").unlink()
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", queries, "--force")
    assert json.loads((queries / "manifest.json").read_text())["tool"] == "scaf"


def test_export_force_only_replaces_its_own_files(capsys, tmp_path, queries):
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--workers", 1, "--out", tmp_path / "run")
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "important.txt").write_text("keep me")
    (victim / "export.json").write_text(json.dumps({"artifact": "export", "files": [{"file": "important.txt"}]}))
    res = scaf(capsys, "export", "--run", tmp_path / "run", "--out", victim, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and (victim / "important.txt").read_text() == "keep me"
    out = tmp_path / "hits"
    scaf(capsys, "export", "--run", tmp_path / "run", "--out", out)
    (out / "analysis.ipynb").write_text("{}")
    res = scaf(capsys, "export", "--run", tmp_path / "run", "--out", out, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and res["error"]["details"]["foreign_entries"] == ["analysis.ipynb"]
    (out / "analysis.ipynb").unlink()
    scaf(capsys, "export", "--run", tmp_path / "run", "--level", "groups", "--out", out, "--force")
    assert sorted(p.name for p in out.iterdir()) == ["export.json", "groups.parquet"]


# ---- 2. scaffold extraction without RDKit's MurckoDecompose; broken chemistry fails loudly -----

CRAFTED = """Cn1cccc1 C[n+]1ccccc1 [O-][n+]1ccccc1 Cn1cnc2ccccc12 c1ccc(-n2cccc2)cc1 O=C1CCCCC1 S=C1CCCCC1
CN=C1CCCCC1 CC=C1CCCCC1 O=S(=O)(c1ccccc1)c1ccccc1 O=C(c1ccccc1)c1ccccc1 O=P(c1ccccc1)(c1ccccc1)c1ccccc1
C1CC2(CCC1)CCCC2 C1CC2CCC1C2 [O-][N+](=O)c1ccccc1 C[C@H](c1ccccc1)C1CCCCC1 C[C@@]1(O)CCCC[C@H]1C
[NH3+]C1CCCCC1 C[N+](C)(C)c1ccccc1 Cc1ccc2[nH]ccc2c1 Cn1ccc2ccccc21 C[Si](C)(C)c1ccccc1 CB(C)c1ccccc1
C1CCCCCCCCCCC1 O=C1NC(=O)c2ccccc12 CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21 C#Cc1ccccc1 CC(=C)c1ccccc1
Cc1cc[n+]([O-])cc1 C[S+](C)c1ccccc1 Cc1nnn[nH]1 Cc1nnnn1C [CH2]c1ccccc1 C[C]1CCCCC1 C[N]1CCCCC1
c1ccc2c(c1)Cc1ccccc1-2 O=c1cc[nH]cc1 Cn1ccc(=O)cc1 C[n+]1cccn1C CN1C=CC=CC1 Cc1ccc(C)n1C
OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O Cc1c[nH+]cn1C
C[B-](C)(C)c1ccccc1 c1ccc(cc1)[I+]c1ccccc1 CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O
CCC[C@@H]1CCCC[N@@+]1(C)CC C=C1CCCCC1=C O=C1C=CC(=O)C=C1 CS(=O)(=O)c1ccccc1 CN=S(C)(=O)c1ccccc1
CP(C)(=O)c1ccccc1 OB(O)c1ccccc1 [Fe].c1ccccc1 Cc1ccco1 Cc1cccs1 C[P+](C)(C)c1ccccc1""".split()


def test_own_scaffold_equals_rdkit_helper_on_real_molecules():
    from rdkit import Chem, RDConfig
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles("Cc1ccccc1"))
    except RuntimeError as exc:                     # the build this replacement exists for
        pytest.skip(f"RDKit's own helper fails here: {exc}")
    corpus = list(CRAFTED) + molgen.molecules(99, 5000)
    nci = os.path.join(RDConfig.RDDataDir, "NCI", "first_5K.smi")
    if os.path.exists(nci):
        with open(nci) as f:
            corpus += [line.split()[0] for line in f if line.strip()]

    def key(func, mol):
        try:
            return Chem.MolToSmiles(func(mol))
        except Exception as exc:
            return f"<{type(exc).__name__}>"

    compared = 0
    for smiles in corpus:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        prepared = chem._search_copy(smiles)[1]      # as the pipeline sees it
        for m in (mol, prepared):
            if m is None:
                continue
            compared += 1
            assert key(chem.murcko_scaffold, m) == key(MurckoScaffold.GetScaffoldForMol, m), smiles
    assert compared > 9000


def test_known_scaffolds_without_the_rdkit_helper():
    """Fixed expectations, so the check also means something where RDKit's helper is broken."""
    expected = {"Cc1ccccc1": "c1ccccc1", "CCc1ccc(Oc2ncccc2C)cc1": "c1ccc(Oc2ccccn2)cc1",
                "O=C1CCCCC1C": "O=C1CCCCC1", "Cn1cccc1": "c1cc[nH]c1", "CS(=O)(=O)c1ccccc1": "c1ccccc1",
                "O=S(=O)(c1ccccc1)c1ccccc1": "O=S(=O)(c1ccccc1)c1ccccc1", "CC=C1CCCCC1": "C=C1CCCCC1",
                "C[n+]1ccccc1": "c1cc[nH+]cc1", "C[C@H](c1ccccc1)C1CCCCC1": "c1ccc(CC2CCCCC2)cc1"}
    for smiles, key in expected.items():
        res = chem.scaffold_key(smiles)
        assert (res.status, res.kind, res.key) == (chem.OK, chem.KIND_RING, key), smiles
    chem.self_check()


def test_broken_chemistry_is_an_error_not_an_empty_index(capsys, tmp_path, monkeypatch):
    catalog = simple_catalog(tmp_path)
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], SEEDS)

    def bad_any_cast(mol):
        raise RuntimeError("bad any cast")

    monkeypatch.setattr(chem, "murcko_scaffold", bad_any_cast)
    monkeypatch.setattr(chem, "_checked", set())
    for argv in (["build", "--catalog", catalog, "--out", tmp_path / "index", "--workers", 1],
                 ["cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q"],
                 ["doctor"]):
        res = scaf(capsys, *argv, expect_ok=False)
        assert res["error"]["code"] == "CHEMISTRY_BROKEN" and res["_status"] == 15
        assert "bad any cast" in res["error"]["message"]
    assert not (tmp_path / "index").exists() and not (tmp_path / "q").exists()
    monkeypatch.undo()
    built = scaf(capsys, "build", "--catalog", catalog, "--out", tmp_path / "index", "--workers", 1)
    assert built["valid_rows"] == 4 and built["rejected_rows"] == 0


# ---- 3. a changed column mapping must not resume onto old chunks -------------------------------

@pytest.mark.parametrize("command", ["build", "scan"])
def test_resume_refuses_a_changed_column_mapping(capsys, tmp_path, monkeypatch, queries, command):
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smi_a", "smi_b"],
              [["x", "V0", "CCC", "CCO"], ["x", "V1", "CCC", "CCO"]])
    catalog = tmp_path / "catalog.json"
    out = tmp_path / "out"
    argv = [command, "--catalog", catalog, "--chunk-rows", 1, "--workers", 1, "--out", out]
    if command == "scan":
        argv += ["--queries", queries]
    write_catalog(catalog, [{"path": "ext.tsv"}], {"smiles": "smi_a"})
    monkeypatch.setenv(parallel.FAULT_ENV, "1")
    scaf(capsys, *argv, expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)
    write_catalog(catalog, [{"path": "ext.tsv"}], {"smiles": "smi_b"})
    res = scaf(capsys, *argv, expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and "different settings" in res["error"]["message"]
    done = scaf(capsys, *argv, "--force")
    assert done["resumed"] is False
    if command == "build":
        rows = [r["original_smiles"] for f in sorted((out / "catalog_rows").glob("*.parquet"))
                for r in pq.read_table(f).to_pylist()]
        assert rows == ["CCO", "CCO"]
        assert json.loads((out / "manifest.json").read_text())["inputs"][0]["columns"]["smiles"] == "smi_b"
    else:
        hits = pq.read_table(out / "group_hits.parquet").to_pylist()
        assert [h["target_key"] for h in hits] == ["CCO"] and hits[0]["member_count"] == 2


# ---- 4. the digest covers the catalog definition, not only the file bytes ----------------------

def test_index_digest_depends_on_constants_and_column_mapping(capsys, tmp_path, queries):
    write_tsv(tmp_path / "ext.tsv", ["vendor_id", "smiles", "alt"],
              [["V0", "Oc1ccccc1", "CCO"], ["V1", "CCc1ccccc1", "CCO"]])
    digests = {}
    for name, files, columns in (("a", [{"path": "ext.tsv", "source_id": "A"}], None),
                                 ("b", [{"path": "ext.tsv", "source_id": "B"}], None),
                                 ("c", [{"path": "ext.tsv", "source_id": "A"}], {"smiles": "alt"})):
        write_catalog(tmp_path / f"{name}.json", files, columns)
        built = scaf(capsys, "build", "--catalog", tmp_path / f"{name}.json", "--out", tmp_path / f"index-{name}",
                     "--workers", 1)
        digests[name] = built["index_digest"]
    assert len(set(digests.values())) == 3
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index-a", "--workers", 1,
         "--out", tmp_path / "run")
    wrong = scaf(capsys, "export", "--run", tmp_path / "run", "--index", tmp_path / "index-b",
                 "--out", tmp_path / "x", expect_ok=False)
    assert wrong["error"]["code"] == "CONFIG_MISMATCH"
    right = scaf(capsys, "export", "--run", tmp_path / "run", "--index", tmp_path / "index-a", "--out", tmp_path / "x")
    rows = [r for f in right["files"] for r in pq.read_table(tmp_path / "x" / f["file"]).to_pylist()]
    assert {r["source_id"] for r in rows} == {"A"} and len(rows) == 2
    # scan uses the same definition for its run id
    ids = {name: scaf(capsys, "scan", "--queries", queries, "--catalog", tmp_path / f"{name}.json", "--workers", 1,
                      "--out", tmp_path / f"scan-{name}")["run_id"] for name in ("a", "b")}
    assert ids["a"] != ids["b"]


# ---- 5. an input replaced while it is being processed -----------------------------------------

def _swap_after_plan(monkeypatch, swap):
    real = io_tables.plan_inputs

    def plan_then_swap(*args, **kwargs):
        plan = real(*args, **kwargs)
        swap()
        return plan

    monkeypatch.setattr(io_tables, "plan_inputs", plan_then_swap)


@pytest.mark.parametrize("command", ["build", "scan"])
@pytest.mark.parametrize("kind", ["tsv", "gzip", "parquet"])
def test_input_replaced_between_planning_and_reading(capsys, tmp_path, monkeypatch, queries, command, kind):
    original = [["x", f"V{i}", "CCC"] for i in range(6)]
    replaced = [["x", f"V{i}", "CCN"] for i in range(6)]                     # same length
    name = {"tsv": "ext.tsv", "gzip": "ext.tsv.gz", "parquet": "ext.parquet"}[kind]
    path = tmp_path / name

    def write(rows):
        if kind == "parquet":
            pq.write_table(pa.table({"source_id": [r[0] for r in rows], "vendor_id": [r[1] for r in rows],
                                     "smiles": [r[2] for r in rows]}), path, row_group_size=2)
        else:
            text = "source_id\tvendor_id\tsmiles\n" + "".join("\t".join(r) + "\n" for r in rows)
            if kind == "gzip":
                with gzip.GzipFile(path, "wb", mtime=0) as f:
                    f.write(text.encode())
            else:
                path.write_text(text)

    write(original)
    write_catalog(tmp_path / "catalog.json", [{"path": name}])
    out = tmp_path / "out"
    argv = [command, "--catalog", tmp_path / "catalog.json", "--chunk-rows", 2, "--workers", 1, "--out", out]
    if command == "scan":
        argv += ["--queries", queries]

    def swap():
        time.sleep(0.01)
        write(replaced)

    _swap_after_plan(monkeypatch, swap)
    res = scaf(capsys, *argv, expect_ok=False)
    assert res["error"]["code"] == "CHECKSUM_CHANGED" and res["_status"] == 6
    assert not (out / "manifest.json").exists()                              # nothing published
    monkeypatch.undo()
    # With the changed file in place the interrupted run is not continued ...
    res = scaf(capsys, *argv, expect_ok=False)
    assert res["error"]["code"] == "CHECKSUM_CHANGED"
    # ... and after restoring the original, the same command (no --force) finishes with
    # nothing of the replaced content in the result.
    write(original)
    done = scaf(capsys, *argv)
    if command == "build":
        rows = {r["original_smiles"] for f in (out / "catalog_rows").glob("*.parquet")
                for r in pq.read_table(f).to_pylist()}
        assert rows == {"CCC"} and done["input_rows"] == 6
        assert scaf(capsys, "verify", out, "--deep")["failed"] == 0


# ---- 6. include_ring_membership: false reaches the fingerprint ---------------------------------

def test_ring_membership_setting_changes_the_search_result(capsys, tmp_path):
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "C1CCC(CC1)CCC1CCCCC1"]])
    simple_catalog(tmp_path, [["x", "V0", "C1CCC(CC1)CCCC1CCCCC1"]])
    results = {}
    for name, text in (("default", ""), ("off", "fingerprint:\n  include_ring_membership: false\n")):
        cfg = tmp_path / f"chem-{name}.yml"
        cfg.write_text(text)
        scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--config", cfg, "--out", tmp_path / f"q-{name}")
        scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--config", cfg, "--workers", 1,
             "--out", tmp_path / f"i-{name}")
        scaf(capsys, "search", "--queries", tmp_path / f"q-{name}", "--index", tmp_path / f"i-{name}",
             "--threshold", "0.5", "--workers", 1, "--out", tmp_path / f"r-{name}")
        hit = pq.read_table(tmp_path / f"r-{name}" / "group_hits.parquet").to_pylist()[0]
        results[name] = (hit["score_num"], hit["score_den"])
        at_default = scaf(capsys, "search", "--queries", tmp_path / f"q-{name}", "--index", tmp_path / f"i-{name}",
                          "--workers", 1, "--out", tmp_path / f"d-{name}")
        results[name + "@0.75"] = at_default["group_scaffold_hits"]
    assert results["default"] == (11, 15) and results["off"] == (9, 11)
    assert results["default@0.75"] == 0 and results["off@0.75"] == 1          # the hit the review saw missing
    mixed = scaf(capsys, "search", "--queries", tmp_path / "q-default", "--index", tmp_path / "i-off",
                 "--out", tmp_path / "mixed", expect_ok=False)
    assert mixed["error"]["code"] == "CONFIG_MISMATCH"


# ---- 7. scan export reads only the row ranges a window needs -----------------------------------

def test_scan_export_window_never_loads_a_whole_scaffold(capsys, tmp_path, monkeypatch, queries):
    rows = [["x", f"V{i}", "Cc1ccccc1" if i % 2 else "CCc1ccccc1"] for i in range(600)]
    catalog = simple_catalog(tmp_path, rows)
    scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--chunk-rows", 200, "--workers", 1,
         "--out", tmp_path / "scan")
    scaf(capsys, "build", "--catalog", catalog, "--chunk-rows", 200, "--workers", 1, "--out", tmp_path / "index")
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--workers", 1,
         "--out", tmp_path / "search")
    scaf(capsys, "export", "--run", tmp_path / "search", "--out", tmp_path / "want")
    want = pq.read_table(tmp_path / "want" / "G0003.parquet")

    monkeypatch.setattr(export, "WINDOW_ROWS", 10)
    seen = []
    real = export._scan_rows

    def spy(*args, **kwargs):
        table = real(*args, **kwargs)
        seen.append(table.num_rows)
        return table

    concatenated = []
    real_concat = pa.concat_tables

    def concat_spy(tables, *args, **kwargs):
        tables = list(tables)
        concatenated.append(sum(t.num_rows for t in tables))
        return real_concat(tables, *args, **kwargs)

    monkeypatch.setattr(export, "_scan_rows", spy)
    monkeypatch.setattr(pa, "concat_tables", concat_spy)
    exp = scaf(capsys, "export", "--run", tmp_path / "scan", "--part-rows", 250, "--out", tmp_path / "got")
    monkeypatch.undo()
    assert exp["rows_written"] == 600 and len(seen) == 60 and max(seen) == 10
    assert max(concatenated) <= 10                     # never the 600 rows of the scaffold at once
    got = pa.concat_tables([pq.read_table(tmp_path / "got" / f["file"]) for f in exp["files"]
                            if f["group_id"] == "G0003"])
    assert got.equals(want) and [f["rows"] for f in exp["files"] if f["rows"]] == [250, 250, 100]
    assert scaf(capsys, "verify", tmp_path / "scan", "--deep")["failed"] == 0


# ---- 8. counts are exported without opening the hit table --------------------------------------

def test_group_counts_do_not_read_the_hits(capsys, tmp_path, monkeypatch, queries):
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--workers", 1, "--out", tmp_path / "run")
    real = pq.read_table
    opened = []

    def guarded(source, *args, **kwargs):
        opened.append((os.path.basename(str(source)), kwargs.get("filters")))
        if str(source).endswith("group_hits.parquet") and guarded.forbid:
            raise AssertionError("group_hits.parquet was opened for a counts-only export")
        return real(source, *args, **kwargs)

    guarded.forbid = True
    monkeypatch.setattr(export.pq, "read_table", guarded)
    counts = scaf(capsys, "export", "--run", tmp_path / "run", "--level", "groups", "--out", tmp_path / "c")
    assert sum(g["compound_count"] for g in counts["group_counts"]) == 3
    assert [name for name, _ in opened] == ["group_counts.parquet"]
    guarded.forbid = False
    one = scaf(capsys, "export", "--run", tmp_path / "run", "--level", "scaffolds", "--group", "G0001",
               "--out", tmp_path / "s")
    assert ("group_hits.parquet", [("group_id", "==", "G0001")]) in opened and one["rows_written"] == 1


# ---- 9. verify --deep notices edited row files -------------------------------------------------

def _rewrite_first_vendor(path):
    table = pq.read_table(path)
    column = table["vendor_id"].to_pylist()
    column[0] = "TAMPERED"
    index = table.schema.get_field_index("vendor_id")
    pq.write_table(table.set_column(index, "vendor_id", pa.array(column, pa.string())), path, compression="zstd")


def test_deep_verify_detects_edited_catalog_and_hit_rows(capsys, tmp_path, queries):
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "build", "--catalog", catalog, "--workers", 1, "--out", tmp_path / "index")
    scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--workers", 1, "--out", tmp_path / "scan")
    for root, sub in ((tmp_path / "index", "catalog_rows"), (tmp_path / "scan", "hit_rows")):
        assert scaf(capsys, "verify", root, "--deep")["failed"] == 0
        shallow = scaf(capsys, "verify", root)
        assert any(c["name"] == "chunk_file_checksums" and c["ok"] is None for c in shallow["checks"])
        _rewrite_first_vendor(next((root / sub).glob("chunk-*.parquet")))
        res = scaf(capsys, "verify", root, "--deep", expect_ok=False)
        assert res["error"]["code"] == "VERIFY_FAILED"
        failed = [c["name"] for c in res["error"]["details"]["checks"] if c["ok"] is False]
        assert failed == ["chunk_file_checksums"]


# ---- 10. --engine auto without a usable GPU backend --------------------------------------------

def test_auto_engine_does_not_pick_a_gpu_without_cupy(monkeypatch):
    import importlib.util
    monkeypatch.setattr(gpuinfo, "select_devices", lambda *a, **k: [0])          # NVML sees an idle GPU
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "cupy" else object())
    engine, devices, reason = search.choose_engine("auto", 10 ** 9, 1, "auto", 1)
    assert (engine, devices) == ("cpu", []) and "CuPy" in reason


def test_auto_engine_finishes_on_the_cpu_when_the_gpu_cannot_start(capsys, tmp_path, monkeypatch, queries):
    import importlib.util
    from chemotype import kernel_gpu
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "build", "--catalog", catalog, "--workers", 1, "--out", tmp_path / "index")
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--workers", 1,
         "--out", tmp_path / "cpu")
    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "cupy" else real_find(name, *a))
    monkeypatch.setattr(gpuinfo, "select_devices", lambda *a, **k: [0])
    monkeypatch.setattr(search, "AUTO_GPU_START_S", -1e9)                         # make the estimate favour the GPU

    def no_gpu(device):
        raise ScafError("GPU_UNAVAILABLE", "CuPy is not importable: simulated")

    monkeypatch.setattr(kernel_gpu, "use_device", no_gpu)
    res = scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--engine", "auto",
               "--workers", 1, "--out", tmp_path / "auto")
    assert res["engine"] == "cpu" and res["engine_requested"] == "auto" and "could not be started" in res["engine_reason"]
    for name in ("group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet"):
        assert (tmp_path / "auto" / name).read_bytes() == (tmp_path / "cpu" / name).read_bytes()
    # An explicit --engine gpu still fails instead of silently using the CPU.
    res = scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--engine", "gpu",
               "--out", tmp_path / "gpu", expect_ok=False)
    assert res["error"]["code"] == "GPU_UNAVAILABLE"


# ---- 11. a GPU that somebody else is using is not idle -----------------------------------------

def test_idle_needs_no_process_low_memory_and_no_load():
    base = {"memory_total_mb": 98304, "memory_used_mb": 635, "compute_processes": 0, "utilization_percent": 0}
    assert gpuinfo.idle_state(base) == {"idle": True, "busy_reason": None}
    three_gib = gpuinfo.idle_state({**base, "memory_used_mb": 635 + 3072})        # the reviewer's case
    assert three_gib["idle"] is False and "MiB of memory in use" in three_gib["busy_reason"]
    small_job = gpuinfo.idle_state({**base, "compute_processes": 1, "memory_used_mb": 900})
    assert small_job["idle"] is False and "compute process" in small_job["busy_reason"]
    computing = gpuinfo.idle_state({**base, "utilization_percent": 60})
    assert computing["idle"] is False and "utilization" in computing["busy_reason"]
    unknown = gpuinfo.idle_state({**base, "compute_processes": None, "utilization_percent": None})
    assert unknown["idle"] is True                                                # e.g. inside a container
    devices = [{"index": i, **d, **gpuinfo.idle_state(d)} for i, d in enumerate(
        [{**base, "memory_used_mb": 3707}, {**base, "compute_processes": 2}, base])]
    assert gpuinfo.select_devices("auto", 3, devices) == [2]
    assert gpuinfo.select_devices("0", 1, devices) == [0]                         # explicit choice is honoured


def _nvml(used_mb, utilization=0, processes=None, n=1):
    return [{"name": "X", "uuid": f"GPU-{i}", "memory_total_mb": 98304, "memory_used_mb": used_mb,
             "utilization_percent": utilization, "compute_processes": processes} for i in range(n)]


def test_a_device_this_process_uses_counts_only_its_own_footprint(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(gpuinfo, "HELD_SETTLE_S", 0.2)
    monkeypatch.setattr(gpuinfo, "HELD_POLL_S", 0.05)
    own_pool = 300 << 20
    monkeypatch.setattr(gpuinfo, "_HELD", {0: lambda: own_pool})

    def state(**kw):
        monkeypatch.setattr(gpuinfo, "_nvml_devices", lambda: _nvml(**kw))
        return gpuinfo.visible_devices()[0]

    # Baseline + our context + our pool: still ours.
    mine = state(used_mb=635 + 600 + 300)
    assert mine["idle"] is True and mine["held_by_this_process"] is True
    assert gpuinfo.select_devices("auto", 1) == [0]
    # The reviewer's case: 16 GiB in use and 100% utilization that this process cannot account for.
    loaded = state(used_mb=16 * 1024, utilization=100)
    assert loaded["idle"] is False
    assert "beyond this process's own" in loaded["busy_reason"] and "utilization" in loaded["busy_reason"]
    with pytest.raises(ScafError) as err:
        gpuinfo.select_devices("auto", 1)
    assert err.value.code == "GPU_UNAVAILABLE"
    # Memory alone, or load alone, is enough.
    assert state(used_mb=16 * 1024)["idle"] is False
    assert state(used_mb=635 + 600, utilization=100)["idle"] is False
    # A foreign process that NVML can see is decisive even when the numbers are small.
    assert state(used_mb=1200, processes=1)["idle"] is False
    # Our own last kernel draining from the utilization average is waited out.
    samples = iter([60, 30, 0, 0, 0, 0])
    monkeypatch.setattr(gpuinfo, "_nvml_devices", lambda: _nvml(used_mb=1400, utilization=next(samples)))
    assert gpuinfo.visible_devices()[0]["idle"] is True


# ---- 12. MIG devices in CUDA_VISIBLE_DEVICES ---------------------------------------------------

def test_mig_devices_are_enumerated_by_cuda(monkeypatch):
    nvml = [{"name": "X", "uuid": f"GPU-aaaa{i}", "memory_total_mb": 1000, "memory_used_mb": 0,
             "utilization_percent": 0, "compute_processes": 0} for i in range(2)]
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for spec in ("MIG-41b44eae-ff39-5c11-8b6d-6f5a5d1e5b9c", "MIG-GPU-aaaa0/1/0",
                 "GPU-aaaa1,MIG-41b44eae-ff39-5c11-8b6d-6f5a5d1e5b9c"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", spec)
        assert gpuinfo._apply_visible(nvml) is None                               # not ours to resolve
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-41b44eae-ff39-5c11-8b6d-6f5a5d1e5b9c")
    monkeypatch.setattr(gpuinfo, "_nvml_devices", lambda: nvml)
    cuda_view = [{"name": None, "uuid": None, "memory_total_mb": 24000, "memory_used_mb": 10,
                  "utilization_percent": None, "compute_processes": None}]
    monkeypatch.setattr(gpuinfo, "_cupy_devices", lambda: cuda_view)
    devices = gpuinfo.visible_devices()
    assert len(devices) == 1 and devices[0]["index"] == 0 and devices[0]["memory_total_mb"] == 24000
    assert gpuinfo.select_devices("0", 1) == [0] and gpuinfo.select_devices("auto", 1) == [0]


# ================================ second review round ===========================================

# ---- A. --force and private files below the top level -----------------------------------------

def test_force_refuses_private_files_inside_scaf_subdirectories(capsys, tmp_path, monkeypatch, queries):
    catalog = simple_catalog(tmp_path)
    index = tmp_path / "index"
    argv = ["build", "--catalog", catalog, "--workers", 1, "--out", index]
    scaf(capsys, *argv)
    shard = sorted((index / "shards").iterdir())[0]
    before = (index / "manifest.json").read_bytes()

    def expect_refusal(rel, make):
        make(index / rel)
        res = scaf(capsys, *argv, "--force", expect_ok=False)
        assert res["error"]["code"] == "OUTPUT_EXISTS", rel
        assert res["error"]["details"]["foreign_entries"] == [rel]
        assert (index / rel).exists() or (index / rel).is_symlink()
        assert (index / "manifest.json").read_bytes() == before          # nothing was deleted
        target = index / rel
        if target.is_dir() and not target.is_symlink():
            import shutil
            shutil.rmtree(target)
        else:
            target.unlink()

    text = lambda path: path.write_text("my notes")
    expect_refusal("catalog_rows/notes.txt", text)                        # the reviewer's case
    expect_refusal(f"shards/{shard.name}/notes.txt", text)
    expect_refusal("_tasks/readme.md", text)
    expect_refusal("shards/README", text)
    expect_refusal("shards/zz", lambda path: (path.mkdir(), (path / "fp.bin").write_bytes(b"x")))
    expect_refusal("catalog_rows/sub", lambda path: path.mkdir())
    # a file named like scaf's own but not listed in the manifest
    expect_refusal("catalog_rows/chunk-000777.parquet",
                   lambda path: path.write_bytes((index / "catalog_rows" / "chunk-000000.parquet").read_bytes()))
    expect_refusal("catalog_rows/link.parquet", lambda path: path.symlink_to(tmp_path / "ext.tsv"))
    assert scaf(capsys, *argv, "--force")["resumed"] is False              # clean again: allowed

    # The same holds for an interrupted (unpublished) run and for a scan run.
    rows = [["x", f"V{i}", "Oc1ccccc1"] for i in range(6)]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    monkeypatch.setenv(parallel.FAULT_ENV, "1")
    scaf(capsys, *argv, "--chunk-rows", 2, "--force", expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)
    (index / "spill" / "notes.txt").write_text("mine")
    res = scaf(capsys, *argv, "--chunk-rows", 2, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and res["error"]["details"]["foreign_entries"] == ["spill/notes.txt"]
    (index / "spill" / "notes.txt").unlink()
    scaf(capsys, *argv, "--chunk-rows", 2, "--force")
    run = tmp_path / "run"
    scan = ["scan", "--queries", queries, "--catalog", catalog, "--workers", 1, "--out", run]
    scaf(capsys, *scan)
    (run / "hit_rows" / "notes.txt").write_text("mine")
    res = scaf(capsys, *scan, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and res["error"]["details"]["foreign_entries"] == ["hit_rows/notes.txt"]
    assert (run / "hit_rows" / "notes.txt").read_text() == "mine"


# ---- B/C. the file changes during planning, or between verified and unverified chunks ----------

def _three_group_input(tmp_path, kind):
    name = {"tsv": "ext.tsv", "gzip": "ext.tsv.gz", "parquet": "ext.parquet"}[kind]
    path = tmp_path / name

    def write(smiles):
        rows = [["x", f"V{i}", smiles] for i in range(6)]
        if kind == "parquet":
            pq.write_table(pa.table({"source_id": [r[0] for r in rows], "vendor_id": [r[1] for r in rows],
                                     "smiles": [r[2] for r in rows]}), path, row_group_size=2)
        else:
            text = "source_id\tvendor_id\tsmiles\n" + "".join("\t".join(r) + "\n" for r in rows)
            if kind == "gzip":
                with gzip.GzipFile(path, "wb", mtime=0) as f:
                    f.write(text.encode())
            else:
                path.write_text(text)

    write_catalog(tmp_path / "catalog.json", [{"path": name}])
    return path, write


def _stored_smiles(out, command):
    sub = "catalog_rows" if command == "build" else "hit_rows"
    return sorted(r["original_smiles"] for f in (out / sub).glob("*.parquet") for r in pq.read_table(f).to_pylist())


@pytest.mark.parametrize("command", ["build", "scan"])
@pytest.mark.parametrize("kind", ["gzip", "parquet"])
def test_file_replaced_during_planning_is_refused(capsys, tmp_path, monkeypatch, command, kind):
    """Between hashing the file and reading it a second time (decompressing, decoding)."""
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "CCC"], ["S2", "CCN"]])
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    path, write = _three_group_input(tmp_path, kind)
    write("CCC")
    assert len(path.read_bytes()) > 0
    size = path.stat().st_size
    out = tmp_path / "out"
    argv = [command, "--catalog", tmp_path / "catalog.json", "--chunk-rows", 2, "--workers", 1, "--out", out]
    if command == "scan":
        argv += ["--queries", tmp_path / "q"]

    target, attribute = (io_tables.gzip, "open") if kind == "gzip" else (io_tables.pq, "ParquetFile")
    real = getattr(target, attribute)
    swapped = []

    def swap_then_open(*args, **kwargs):
        if not swapped:
            swapped.append(True)
            write("CCN")                                  # same size, other content
        return real(*args, **kwargs)

    monkeypatch.setattr(target, attribute, swap_then_open)
    res = scaf(capsys, *argv, expect_ok=False)
    monkeypatch.undo()
    assert swapped and path.stat().st_size == size
    assert res["error"]["code"] == "CHECKSUM_CHANGED" and "planned" in res["error"]["message"]
    assert not (out / "manifest.json").exists()
    write("CCC")
    done = scaf(capsys, *argv)                            # restored: the same command, no --force
    assert set(_stored_smiles(out, command)) == {"CCC"}
    assert scaf(capsys, "verify", out, "--deep")["failed"] == 0
    sha = json.loads((out / "manifest.json").read_text())["inputs"][0]["sha256"]
    import hashlib
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest() and done["ok"]


@pytest.mark.parametrize("command", ["build", "scan"])
@pytest.mark.parametrize("kind", ["tsv", "gzip", "parquet"])
def test_resume_after_a_mid_run_replacement_keeps_only_verified_chunks(capsys, tmp_path, monkeypatch, command, kind):
    """One chunk is finished from the original file, then the file is replaced, detected, restored.

    The rerun (without --force) must reuse the verified chunk and contain no replaced row.
    """
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "CCC"], ["S2", "CCN"]])
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    path, write = _three_group_input(tmp_path, kind)
    write("CCC")
    out = tmp_path / "out"
    argv = [command, "--catalog", tmp_path / "catalog.json", "--chunk-rows", 2, "--workers", 1, "--out", out]
    if command == "scan":
        argv += ["--queries", tmp_path / "q"]
    swap_after = 2 if command == "scan" else 1            # scan also reads chunk 0 once as a sample
    real = io_tables.read_payload
    calls = []

    def read_then_swap(payload, logical):
        result = real(payload, logical)
        calls.append(payload["chunk_id"])
        if len(calls) == swap_after:
            write("CCN")
        return result

    def stream_then_differ(payload, logical):
        # gzip chunks reach the worker as bytes already read from the stream, so the
        # replacement shows up as a payload that no longer has the planned content.
        calls.append(payload["chunk_id"])
        if len(calls) > swap_after and "data" in payload:
            payload = {**payload, "data": payload["data"].replace(b"CCC", b"CCN")}
        return real(payload, logical)

    monkeypatch.setattr(io_tables, "read_payload", stream_then_differ if kind == "gzip" else read_then_swap)
    res = scaf(capsys, *argv, expect_ok=False)
    monkeypatch.undo()
    assert res["error"]["code"] == "CHECKSUM_CHANGED"
    assert not (out / "manifest.json").exists()
    finished = sorted(p.name for p in (out / "_tasks").glob("*.json"))
    assert len(finished) == 1                             # only the chunk read from the original file
    write("CCC")
    done = scaf(capsys, *argv)                            # no --force
    assert done["resumed"] is True and done["tasks_reused"] == 1
    assert set(_stored_smiles(out, command)) == {"CCC"} and len(_stored_smiles(out, command)) == 6
    assert scaf(capsys, "verify", out, "--deep")["failed"] == 0


# ---- D. one huge row group must not be decoded for a small window -------------------------------

def test_scan_export_decodes_only_the_row_groups_it_needs(capsys, tmp_path, monkeypatch, queries):
    from chemotype import runs
    n = 20100
    smiles = ["Cc1ccccc1" if i % 2 else "CCc1ccccc1" for i in range(n)]
    pq.write_table(pa.table({"source_id": ["p"] * n, "vendor_id": [f"V{i}" for i in range(n)], "smiles": smiles}),
                   tmp_path / "ext.parquet", row_group_size=n)                # one input row group = one chunk
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.parquet"}])
    monkeypatch.setattr(runs, "HIT_ROWS_GROUP", 1000)
    # --chunk-rows above the row group size keeps it one chunk: the case of one huge chunk file
    scaf(capsys, "scan", "--queries", queries, "--catalog", tmp_path / "catalog.json", "--workers", 1,
         "--chunk-rows", 1000000, "--out", tmp_path / "scan")
    hit_file = tmp_path / "scan" / "hit_rows" / "chunk-000000.parquet"
    meta = pq.ParquetFile(hit_file).metadata
    assert meta.num_rows == n and meta.num_row_groups == 21

    monkeypatch.setattr(export, "WINDOW_ROWS", 100)
    decoded, per_window = [], []
    real_read = pq.ParquetFile.read_row_group

    def counting(self, i, *args, **kwargs):
        table = real_read(self, i, *args, **kwargs)
        decoded.append(table.num_rows)
        return table

    real_scan_rows = export._scan_rows

    def window_spy(*args, **kwargs):
        start = len(decoded)
        table = real_scan_rows(*args, **kwargs)
        per_window.append(sum(decoded[start:]))
        return table

    def no_whole_file(*args, **kwargs):
        raise AssertionError("a hit row file was read whole")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", counting)
    monkeypatch.setattr(export, "_scan_rows", window_spy)
    monkeypatch.setattr(export.pq, "read_table", lambda source, *a, **k: no_whole_file()
                        if "hit_rows" in str(source) else real_read_table(source, *a, **k))
    exp = scaf(capsys, "export", "--run", tmp_path / "scan", "--out", tmp_path / "got")
    monkeypatch.undo()
    assert exp["rows_written"] == n and len(per_window) == 201
    assert max(per_window) <= 2000                         # at most two 1000-row groups per 100-row window
    got = pa.concat_tables([pq.read_table(tmp_path / "got" / f["file"]) for f in exp["files"] if f["rows"]])
    assert got["row_id"].to_pylist() == list(range(n))
    assert got["vendor_id"].to_pylist() == [f"V{i}" for i in range(n)]
    assert scaf(capsys, "verify", tmp_path / "scan", "--deep")["failed"] == 0


real_read_table = pq.read_table


# ---- F. export --force must not destroy the previous export when it cannot produce a new one ----

def test_failed_export_force_leaves_the_previous_export_intact(capsys, tmp_path, monkeypatch, queries):
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "build", "--catalog", catalog, "--workers", 1, "--out", tmp_path / "index")
    run = tmp_path / "run"
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--workers", 1, "--out", run)
    out = tmp_path / "hits"
    scaf(capsys, "export", "--run", run, "--out", out)

    def snapshot():
        return {p.name: p.read_bytes() for p in sorted(out.iterdir())}

    before = snapshot()
    assert len(before) == 4                                # three groups and export.json

    # a failure in the middle of writing
    def boom(*args, **kwargs):
        raise ScafError("INDEX_CORRUPT", "simulated failure while expanding")

    monkeypatch.setattr(export, "_index_rows", boom)
    res = scaf(capsys, "export", "--run", run, "--out", out, "--force", expect_ok=False)
    monkeypatch.undo()
    assert res["error"]["code"] == "INDEX_CORRUPT" and snapshot() == before

    # the reviewer's case: the hit table itself is unreadable
    good = (run / "group_hits.parquet").read_bytes()
    (run / "group_hits.parquet").write_bytes(b"this is not parquet")
    for level in ("compounds", "scaffolds"):
        res = scaf(capsys, "export", "--run", run, "--level", level, "--out", out, "--force", expect_ok=False)
        assert res["error"]["code"] == "INDEX_CORRUPT" and snapshot() == before, level
    counts = scaf(capsys, "export", "--run", run, "--level", "groups", "--out", tmp_path / "counts")
    assert counts["rows_written"] == 3                     # counts still do not need the hit table
    (run / "group_hits.parquet").write_bytes(good)

    # a leftover staging directory of a killed export does not block the next one
    (out / export.STAGING).mkdir()
    (out / export.STAGING / "G0001.parquet").write_bytes(b"partial")
    done = scaf(capsys, "export", "--run", run, "--level", "scaffolds", "--out", out, "--force")
    assert sorted(p.name for p in out.iterdir()) == ["export.json", "scaffolds.parquet"] and done["rows_written"] == 2


def test_a_large_parquet_row_group_is_split_into_chunks(capsys, tmp_path, queries):
    n = 2500
    smiles = [("Oc1ccccc1", "CCc1ccccc1", "CCO", "c1cc", None)[i % 5] for i in range(n)]
    pq.write_table(pa.table({"source_id": ["p"] * n, "vendor_id": list(range(n)), "smiles": smiles}),
                   tmp_path / "ext.parquet", row_group_size=n)                # a single row group
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.parquet"}])
    built = scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--chunk-rows", 400, "--workers", 2,
                 "--out", tmp_path / "index")
    chunks = json.loads((tmp_path / "index" / "manifest.json").read_text())["chunks"]
    assert [c["n_rows"] for c in chunks] == [400] * 6 + [100] and built["input_rows"] == n
    assert built["rejected_by_reason"]["PARSE_ERROR"] == 500 and built["rejected_by_reason"]["EMPTY"] == 500
    rows = [r for f in sorted((tmp_path / "index" / "catalog_rows").glob("*.parquet"))
            for r in pq.read_table(f).to_pylist()]
    assert [r["row_id"] for r in rows] == list(range(n)) and [r["vendor_id"] for r in rows] == [str(i) for i in range(n)]
    assert [r["original_smiles"] for r in rows] == smiles and [r["input_row"] for r in rows] == list(range(1, n + 1))
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--workers", 1, "--out", tmp_path / "s")
    scaf(capsys, "scan", "--queries", queries, "--catalog", tmp_path / "catalog.json", "--chunk-rows", 300,
         "--workers", 2, "--out", tmp_path / "c")
    a = pq.read_table(tmp_path / "s" / "group_hits.parquet").drop_columns(["run_id", "shard_id", "local_id"])
    b = pq.read_table(tmp_path / "c" / "group_hits.parquet").drop_columns(["run_id", "shard_id", "local_id"])
    assert a.to_pylist() == b.to_pylist() and sum(a["member_count"].to_pylist()) == 1500
    for path in ("index", "c"):
        assert scaf(capsys, "verify", tmp_path / path, "--deep")["failed"] == 0



# ================================ third review round ============================================

# ---- 6. own-memory callbacks of two devices -----------------------------------------------------

class _FakeCupy:
    """Per-device default pool, answering for the current device like CuPy's."""

    def __init__(self, pools, current):
        self.pools, self.current = pools, [current]
        outer = self

        class Device:
            def __init__(self, index):
                self.index = index

            def __enter__(self):
                self.previous = outer.current[0]
                outer.current[0] = self.index

            def __exit__(self, *exc):
                outer.current[0] = self.previous

        class Pool:
            def total_bytes(self):
                return outer.pools[outer.current[0]]

        self.cuda = type("cuda", (), {"Device": Device})
        self.get_default_memory_pool = lambda: Pool()


def test_each_device_reports_its_own_pool(monkeypatch):
    from chemotype import kernel_gpu
    fake = _FakeCupy({0: 0, 1: 16 << 30}, current=1)          # the reviewer's state: device 1 is current
    backends = []
    for device in (0, 1):
        backend = object.__new__(kernel_gpu.CupyBackend)
        backend.cp, backend.device = fake, device
        backends.append(backend)
    assert backends[0].pool_bytes() == 0 and backends[1].pool_bytes() == 16 << 30
    assert fake.current[0] == 1                                # the current device is left as it was

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(gpuinfo, "_HELD", {0: backends[0].pool_bytes, 1: backends[1].pool_bytes})
    nvml = [{"name": "X", "uuid": "GPU-0", "memory_total_mb": 98304, "memory_used_mb": 635 + 600 + 12 * 1024,
             "utilization_percent": 0, "compute_processes": None},        # another job holds 12 GiB
            {"name": "X", "uuid": "GPU-1", "memory_total_mb": 98304, "memory_used_mb": 635 + 600 + 16 * 1024,
             "utilization_percent": 0, "compute_processes": None}]        # our own 16 GiB
    monkeypatch.setattr(gpuinfo, "_nvml_devices", lambda: nvml)
    devices = gpuinfo.visible_devices()
    assert [d["idle"] for d in devices] == [False, True]
    assert gpuinfo.select_devices("auto", 2, devices) == [1]


def test_cupy_pool_bytes_on_two_real_devices():
    from chemotype import kernel_gpu
    try:
        idle = gpuinfo.select_devices("auto", 2)
    except ScafError:
        pytest.skip("no idle CUDA device")
    if len(idle) < 2:
        pytest.skip("fewer than two idle CUDA devices")
    first, second = (kernel_gpu.CupyBackend(d) for d in idle[:2])
    cp = first.cp
    with cp.cuda.Device(second.device):
        block = cp.empty(64 << 20, dtype=cp.uint8)                  # 64 MiB on the second device only
    cp.cuda.Device(second.device).use()
    try:
        assert second.pool_bytes() >= 64 << 20
        assert first.pool_bytes() < 64 << 20
    finally:
        del block
        for backend in (first, second):
            with cp.cuda.Device(backend.device):
                cp.get_default_memory_pool().free_all_blocks()



# ---- 1. work of another on-disk format is never reused -----------------------------------------

def _set_format(out, version):
    state = json.loads((out / "_state.json").read_text())
    if version is None:
        state.pop("format_version", None)
    else:
        state["format_version"] = version
    (out / "_state.json").write_text(json.dumps(state))
    for record in (out / "_tasks").glob("*.json"):
        data = json.loads(record.read_text())
        data.pop("format_version", None)
        record.write_text(json.dumps(data))


@pytest.mark.parametrize("command", ["build", "scan"])
def test_interrupted_run_of_another_format_is_not_resumed(capsys, tmp_path, monkeypatch, queries, command):
    rows = [["x", f"V{i}", ("c1ccccc1", "CCO")[i % 2]] for i in range(8)]     # both are reference scaffolds
    catalog = simple_catalog(tmp_path, rows)
    out = tmp_path / "out"
    argv = [command, "--catalog", catalog, "--chunk-rows", 2, "--workers", 1, "--out", out]
    if command == "scan":
        argv += ["--queries", queries]
    monkeypatch.setenv(parallel.FAULT_ENV, "2")
    scaf(capsys, *argv, expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)
    _set_format(out, None)                                   # what an earlier scaf left behind
    res = scaf(capsys, *argv, expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and "another version of scaf" in res["error"]["message"]
    assert "--force" in res["error"]["hint"]
    done = scaf(capsys, *argv, "--force")
    assert done["resumed"] is False and done["tasks_reused"] == 0
    if command == "scan":
        exp = scaf(capsys, "export", "--run", out, "--out", tmp_path / "x")
        rows_out = [r for f in exp["files"] for r in pq.read_table(tmp_path / "x" / f["file"]).to_pylist()]
        assert {(r["original_smiles"], r["target_key"]) for r in rows_out} == {("c1ccccc1", "c1ccccc1"), ("CCO", "CCO")}


@pytest.mark.parametrize("command", ["build", "scan"])
def test_task_records_without_the_expected_input_hash_are_recomputed(capsys, tmp_path, monkeypatch, queries, command):
    rows = [["x", f"V{i}", ("c1ccccc1", "CCC")[i % 2]] for i in range(8)]
    catalog = simple_catalog(tmp_path, rows)
    out = tmp_path / "out"
    argv = [command, "--catalog", catalog, "--chunk-rows", 2, "--workers", 1, "--out", out]
    if command == "scan":
        argv += ["--queries", queries]
    monkeypatch.setenv(parallel.FAULT_ENV, "3")
    scaf(capsys, *argv, expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)
    records = sorted((out / "_tasks").glob("*.json"))
    assert len(records) == 3
    tampered = json.loads(records[0].read_text())
    tampered["result"]["input_sha256"] = "0" * 64           # recorded for other input
    records[0].write_text(json.dumps(tampered))
    untagged = json.loads(records[1].read_text())
    del untagged["format_version"]                           # a record of another format
    records[1].write_text(json.dumps(untagged))
    done = scaf(capsys, *argv)
    assert done["resumed"] is True and done["tasks_reused"] == 1
    assert scaf(capsys, "verify", out, "--deep")["failed"] == 0


def test_published_artifact_of_another_format_is_refused(capsys, tmp_path, queries):
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "scan", "--queries", queries, "--catalog", catalog, "--workers", 1, "--out", tmp_path / "run")
    mf = json.loads((tmp_path / "run" / "manifest.json").read_text())
    mf["format_version"] = 1
    (tmp_path / "run" / "manifest.json").write_text(json.dumps(mf))
    for argv in (["export", "--run", tmp_path / "run", "--out", tmp_path / "x"], ["verify", tmp_path / "run"],
                 ["inspect", tmp_path / "run"]):
        res = scaf(capsys, *argv, expect_ok=False)
        assert res["error"]["code"] == "INDEX_CORRUPT" and "another version of scaf" in res["error"]["message"]


# ---- 2. --force: a command's own files only ------------------------------------------------------

def test_force_accepts_only_the_commands_own_files_and_temporaries(capsys, tmp_path, monkeypatch, queries):
    catalog = simple_catalog(tmp_path)
    index, run = tmp_path / "index", tmp_path / "run"
    build = ["build", "--catalog", catalog, "--workers", 1, "--out", index]
    scan = ["scan", "--queries", queries, "--catalog", catalog, "--workers", 1, "--out", run]
    scaf(capsys, *build)
    scaf(capsys, *scan)

    def refused(argv, root, rel, make):
        make(root / rel)
        res = scaf(capsys, *argv, "--force", expect_ok=False)
        assert res["error"]["code"] == "OUTPUT_EXISTS" and rel in res["error"]["details"]["foreign_entries"], rel
        assert (root / rel).exists()
        (root / rel).unlink()

    copy_of = lambda source: (lambda path: path.write_bytes(source.read_bytes()))
    text = lambda path: path.write_text("mine")
    # the reviewer's two cases
    refused(build, index, "catalog_rows/.notes.tmp", text)
    refused(build, index, "query_members.parquet", copy_of(queries / "query_members.parquet"))
    # temporary files of valid names are not expected in a finished artifact either
    refused(build, index, "catalog_rows/.chunk-000000.parquet.tmp-123", text)
    refused(build, index, ".manifest.json.tmp-1", text)
    # files of another command's layout
    refused(scan, run, "query_scaffolds.parquet", copy_of(queries / "query_scaffolds.parquet"))
    refused(build, index, "group_hits.parquet", copy_of(run / "group_hits.parquet"))
    refused(scan, run, "spill", lambda path: path.write_text("x"))
    assert scaf(capsys, *build, "--force")["ok"] and scaf(capsys, *scan, "--force")["ok"]

    # An interrupted build: scaf's own temporary names are expected, private look-alikes are not.
    rows = [["x", f"V{i}", "Oc1ccccc1"] for i in range(6)]
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], rows)
    monkeypatch.setenv(parallel.FAULT_ENV, "1")
    scaf(capsys, *build, "--chunk-rows", 2, "--force", expect_ok=False)
    monkeypatch.delenv(parallel.FAULT_ENV)
    (index / "catalog_rows" / ".chunk-000001.parquet.tmp-4242").write_text("partial")
    (index / "spill" / ".chunk-000001.arrow.tmp").write_text("partial")
    (index / "_tasks" / ".chunk-000001.json.tmp-4242").write_text("{}")
    (index / "catalog_rows" / ".notes.tmp").write_text("mine")
    res = scaf(capsys, *build, "--chunk-rows", 2, "--force", expect_ok=False)
    assert res["error"]["details"]["foreign_entries"] == ["catalog_rows/.notes.tmp"]
    (index / "catalog_rows" / ".notes.tmp").unlink()
    assert scaf(capsys, *build, "--chunk-rows", 2, "--force")["resumed"] is False


# ---- 3/4. replacing an export can always be undone -----------------------------------------------

@pytest.fixture()
def exported_twice(capsys, tmp_path, queries):
    """A run, an existing export of it, and a second run whose export will replace the first."""
    catalog = simple_catalog(tmp_path)
    scaf(capsys, "build", "--catalog", catalog, "--workers", 1, "--out", tmp_path / "index")
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--workers", 1, "--out", run_a)
    scaf(capsys, "search", "--queries", queries, "--index", tmp_path / "index", "--threshold", "0.3",
         "--workers", 1, "--out", run_b)
    out = tmp_path / "hits"
    scaf(capsys, "export", "--run", run_a, "--out", out)
    scaf(capsys, "export", "--run", run_b, "--out", tmp_path / "expected-new")
    return out, run_b, tmp_path / "expected-new"


def _tree(path):
    return {p.name: p.read_bytes() for p in sorted(path.iterdir()) if p.is_file()} if path.exists() else {}


def _comparable(tree):
    """Export record without its timing fields, for comparing two exports of the same run."""
    out = dict(tree)
    if "export.json" in out:
        record = json.loads(out["export.json"])
        for key in ("out", "write_s", "rows_per_s", "bytes_per_s"):
            record.pop(key, None)
        out["export.json"] = json.dumps(record, sort_keys=True).encode()
    return out


def _count_renames(capsys, out, run_b):
    calls = []
    real = export._rename

    def counting(src, dst):
        calls.append((src, dst))
        return real(src, dst)

    export._rename = counting
    try:
        scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    finally:
        export._rename = real
    return len(calls)


@pytest.mark.parametrize("persistent", [False, True])
def test_export_switch_failing_at_any_step_keeps_a_complete_export(capsys, tmp_path, monkeypatch, exported_twice,
                                                                  persistent):
    import errno
    import shutil
    out, run_b, expected_new = exported_twice
    old = _tree(out)
    probe = tmp_path / "probe"
    shutil.copytree(out, probe)
    steps = _count_renames(capsys, probe, run_b)
    assert steps >= 6                                         # 4 old files out, 4 new files in
    real = export._rename
    for k in range(steps):
        shutil.rmtree(out)
        out.mkdir()
        for name, data in old.items():
            (out / name).write_bytes(data)
        count = {"n": 0}

        def failing(src, dst):
            count["n"] += 1
            if count["n"] > k and (persistent or count["n"] == k + 1):
                raise OSError(errno.ENOSPC, "No space left on device", str(dst))
            return real(src, dst)

        monkeypatch.setattr(export, "_rename", failing)
        res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
        monkeypatch.setattr(export, "_rename", real)
        assert res["error"]["code"] == "IO_ERROR"
        if persistent and k < steps:
            # Even the rollback failed (or the process died here): the next export restores first.
            if (out / export.JOURNAL).exists():
                assert "restoring the previous one" in res["error"]["message"]
                assert export.recover(out) == "rolled back"
        assert _tree(out) == old, (k, persistent)             # exactly the previous export
        assert not any((out / n).exists() for n in (export.STAGING, export.PREVIOUS, export.JOURNAL))
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    assert _comparable(_tree(out)) == _comparable(_tree(expected_new))


def test_export_interrupted_by_a_signal_during_the_switch(capsys, monkeypatch, exported_twice):
    out, run_b, expected_new = exported_twice
    old = _tree(out)
    real = export._rename
    count = {"n": 0}

    def interrupted(src, dst):
        count["n"] += 1
        if count["n"] == 5:                                   # after the old files went to PREVIOUS
            raise KeyboardInterrupt
        return real(src, dst)

    monkeypatch.setattr(export, "_rename", interrupted)
    res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
    monkeypatch.setattr(export, "_rename", real)
    assert res["error"]["code"] == "INTERRUPTED" and _tree(out) == old


def test_a_crash_after_the_commit_leaves_the_new_export(capsys, tmp_path, monkeypatch, exported_twice):
    out, run_b, expected_new = exported_twice
    monkeypatch.setattr(export.shutil, "rmtree", lambda *a, **k: None)    # the process dies before cleanup
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    monkeypatch.undo()
    assert (out / export.PREVIOUS).is_dir() and not (out / export.JOURNAL).exists()
    assert export.recover(out) == "cleaned up"
    assert _comparable(_tree(out)) == _comparable(_tree(expected_new))


def test_staging_left_by_a_killed_writer_is_recovered(capsys, exported_twice):
    out, run_b, expected_new = exported_twice
    staging = out / export.STAGING
    staging.mkdir()
    (staging / ".G0001.parquet.tmp").write_bytes(b"half written")          # the reviewer's case
    (staging / ".export.json.tmp-777").write_text("{")
    (staging / "G0002.parquet").write_bytes(b"complete but unused")
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    assert _comparable(_tree(out)) == _comparable(_tree(expected_new)) and not staging.exists()
    # Something that is not an export leftover is never removed.
    staging.mkdir()
    (staging / "notes.txt").write_text("mine")
    res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and (staging / "notes.txt").read_text() == "mine"
    (staging / "notes.txt").unlink()
    staging.rmdir()
    (out / export.JOURNAL).write_text(json.dumps({"phase": "old", "old": [], "new": []}))   # no scaf marker
    res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and (out / export.JOURNAL).exists()


# ---- 5. Parquet input: every row decoded once, in chunk-sized batches ------------------------------

@pytest.mark.parametrize("command", ["build", "scan"])
def test_parquet_input_is_decoded_once_in_chunk_sized_batches(capsys, tmp_path, monkeypatch, queries, command):
    n = 600
    smiles = [("Oc1ccccc1", "CCc1ccccc1", "CCO", "c1ccncc1")[i % 4] for i in range(n)]
    pq.write_table(pa.table({"source_id": ["p"] * n, "vendor_id": [f"V{i}" for i in range(n)], "smiles": smiles}),
                   tmp_path / "ext.parquet", row_group_size=n)           # the reviewer's single row group
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.parquet"}])
    decoded, batches = [], []
    real_iter = pq.ParquetFile.iter_batches
    real_group = pq.ParquetFile.read_row_group

    def counting(self, *args, **kwargs):
        for batch in real_iter(self, *args, **kwargs):
            decoded.append(batch.num_rows)
            yield batch

    def whole_group(self, *args, **kwargs):
        table = real_group(self, *args, **kwargs)
        decoded.append(("read_row_group", table.num_rows))
        return table

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", counting)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", whole_group)
    def argv_for(catalog, out):
        argv = [command, "--catalog", catalog, "--chunk-rows", 10, "--workers", 2, "--out", out]
        return argv + (["--queries", queries] if command == "scan" else [])

    res = scaf(capsys, *argv_for(tmp_path / "catalog.json", tmp_path / "out"))
    monkeypatch.undo()
    assert not [d for d in decoded if isinstance(d, tuple)]   # the input is never read a row group at a time
    assert max(decoded) <= 10
    # planning reads the file once, processing once more (scan also samples its first chunk)
    assert sum(decoded) <= 2 * n + (10 if command == "scan" else 0)      # was 36,000 in the review
    assert res["input_rows"] == n
    tsv = simple_catalog(tmp_path, [["p", f"V{i}", smi] for i, smi in enumerate(smiles)], name="same.tsv")
    other = scaf(capsys, *argv_for(tsv, tmp_path / "out-tsv"))
    if command == "build":
        assert res["unique_scaffolds"] == other["unique_scaffolds"] and res["valid_rows"] == other["valid_rows"]
    else:
        a = pq.read_table(tmp_path / "out" / "group_hits.parquet").drop_columns(["run_id"])
        b = pq.read_table(tmp_path / "out-tsv" / "group_hits.parquet").drop_columns(["run_id"])
        assert a.equals(b)
    assert scaf(capsys, "verify", tmp_path / "out", "--deep")["failed"] == 0



# ================================ fourth review round ===========================================

def _switch_fixture(tmp_path, old_tree, new_tree):
    """A directory holding ``old_tree`` with ``new_tree`` staged, as run_export leaves it before _switch."""
    import shutil
    out = tmp_path / "switch"

    def reset():
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        for name, data in old_tree.items():
            (out / name).write_bytes(data)
        (out / export.STAGING).mkdir()
        for name, data in new_tree.items():
            (out / export.STAGING / name).write_bytes(data)

    old_names = sorted(old_tree)
    new_names = sorted(n for n in new_tree if n != "export.json") + ["export.json"]
    return out, reset, old_names, new_names


class _Schedule:
    """Replaces export._rename: raises the given exception at the given call numbers."""

    def __init__(self, faults):
        self.faults, self.calls = dict(faults), 0

    def __call__(self, src, dst):
        self.calls += 1
        fault = self.faults.get(self.calls)
        if fault is not None:
            raise fault
        return os.replace(src, dst)


def test_rollback_can_be_interrupted_and_resumed_at_any_step(capsys, tmp_path, monkeypatch, exported_twice):
    """Forward failure at every step, rollback interrupted at every step, recovery interrupted at every
    step: every path ends in the complete previous export."""
    import errno
    out_a, run_b, expected_new = exported_twice
    old_tree, new_tree = _tree(out_a), _tree(expected_new)
    out, reset, old_names, new_names = _switch_fixture(tmp_path, old_tree, new_tree)

    reset()
    clean = _Schedule({})
    monkeypatch.setattr(export, "_rename", clean)
    export._switch(out, old_names, new_names)
    forward_steps = clean.calls
    assert _tree(out) == new_tree and forward_steps == 2 + len(old_names) + len(new_names)

    enospc = OSError(errno.ENOSPC, "No space left on device")
    checked = 0
    for f in range(1, forward_steps + 1):
        # how many renames does the rollback after a failure at step f take?
        reset()
        probe = _Schedule({f: enospc})
        monkeypatch.setattr(export, "_rename", probe)
        with pytest.raises(OSError):
            export._switch(out, old_names, new_names)
        assert _tree(out) == old_tree, f                       # the immediate rollback worked
        rollback_steps = probe.calls - f
        for r in range(1, rollback_steps + 1):
            for r2 in range(0, rollback_steps + 1):
                reset()
                monkeypatch.setattr(export, "_rename", _Schedule({f: enospc, f + r: KeyboardInterrupt()}))
                with pytest.raises(KeyboardInterrupt):
                    export._switch(out, old_names, new_names)   # the process "dies" inside the rollback
                if r2:
                    monkeypatch.setattr(export, "_rename", _Schedule({r2: KeyboardInterrupt()}))
                    try:
                        export.recover(out)                     # ... and again inside the recovery
                    except KeyboardInterrupt:
                        pass
                monkeypatch.setattr(export, "_rename", os.replace)
                export.recover(out)
                assert export.recover(out) is None              # nothing left to do
                assert _tree(out) == old_tree, (f, r, r2)       # never a partial export
                assert not any((out / n).exists() for n in (export.STAGING, export.PREVIOUS, export.JOURNAL))
                checked += 1
    assert checked > 100


def test_the_reviewers_rollback_interruption(capsys, tmp_path, monkeypatch, exported_twice):
    """First new-file rename fails; the rollback is interrupted right after G0001.parquet went back."""
    import errno
    out, run_b, expected_new = exported_twice
    old = _tree(out)
    renames = []

    def scheduled(src, dst):
        renames.append((Path(src).name, Path(dst).parent.name))
        moving_new = Path(src).parent.name == export.STAGING
        restoring = Path(src).parent.name == export.PREVIOUS and Path(dst).parent == out
        if moving_new and not scheduled.failed:
            scheduled.failed = True
            raise OSError(errno.ENOSPC, "No space left on device", str(dst))
        if restoring and Path(src).name == "G0001.parquet":
            os.replace(src, dst)
            raise KeyboardInterrupt                             # stop before export.json comes back
        return os.replace(src, dst)

    from pathlib import Path
    scheduled.failed = False
    monkeypatch.setattr(export, "_rename", scheduled)
    res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
    monkeypatch.undo()
    assert res["error"]["code"] == "INTERRUPTED"
    assert (out / "G0001.parquet").exists() and not (out / "export.json").exists()     # mid-rollback
    assert export.recover(out) == "rolled back"
    assert _tree(out) == old                                    # G0001.parquet survived the second pass
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    assert _comparable(_tree(out)) == _comparable(_tree(expected_new))


def test_a_failing_journal_write_leaves_nothing_in_the_way(capsys, monkeypatch, exported_twice):
    import errno
    out, run_b, expected_new = exported_twice
    old = _tree(out)

    def journal_fails(src, dst):
        if str(dst).endswith(export.JOURNAL):
            raise OSError(errno.ENOSPC, "No space left on device", str(dst))
        return os.replace(src, dst)

    monkeypatch.setattr(export, "_rename", journal_fails)                 # the reviewer's case
    res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
    monkeypatch.undo()
    assert res["error"]["code"] == "IO_ERROR" and _tree(out) == old     # no ..switch.json.tmp-<pid> either
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    assert _comparable(_tree(out)) == _comparable(_tree(expected_new))

    # A hard kill between writing a temporary journal and renaming it leaves one behind.
    (out / f".{export.JOURNAL}.tmp-4242").write_text('{"tool": "scaf", "phase": "ol')
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    assert not list(out.glob(".*"))
    # ... and with a journal in place as well: the journal decides, the temporary goes.
    (out / f".{export.JOURNAL}.tmp-4243").write_text("{")
    (out / export.JOURNAL).write_text(json.dumps({"tool": "scaf", "phase": "old", "old": [], "new": []}))
    assert export.recover(out) == "rolled back" and not list(out.glob(".*"))
    # Something else with a similar name is not ours.
    (out / f".{export.JOURNAL}.tmp-4244").mkdir()
    res = scaf(capsys, "export", "--run", run_b, "--out", out, "--force", expect_ok=False)
    assert res["error"]["code"] == "OUTPUT_EXISTS" and (out / f".{export.JOURNAL}.tmp-4244").is_dir()


def test_atomic_writes_never_leave_their_temporary_file(tmp_path, monkeypatch):
    import errno
    real = os.replace

    def failing(src, dst):
        raise OSError(errno.ENOSPC, "No space left on device", str(dst))

    monkeypatch.setattr(manifest.os, "replace", failing)
    try:
        for write in (lambda: manifest.write_json_atomic(tmp_path / "a.json", {"x": 1}),
                      lambda: manifest.write_bytes_atomic(tmp_path / "b.bin", b"x"),
                      lambda: manifest.write_parquet_atomic(pa.table({"x": [1]}), tmp_path / "c.parquet"),
                      lambda: manifest.write_arrow_atomic(pa.table({"x": [1]}), tmp_path / "d.arrow")):
            with pytest.raises(OSError):
                write()
    finally:
        monkeypatch.setattr(manifest.os, "replace", real)
    assert list(tmp_path.iterdir()) == []



# ================================ fifth review round ============================================

def _rollback_as_of_134c3d6(out, stop_after):
    """The rollback of scaf 134c3d6: delete every new name, then move PREVIOUS back, without
    recording progress. Stops (the process "dies") after ``stop_after`` filesystem steps."""
    steps = 0

    def step():
        nonlocal steps
        if steps == stop_after:
            raise KeyboardInterrupt
        steps += 1

    journal = json.loads((out / export.JOURNAL).read_text())
    if journal["phase"] == "new":
        for name in journal["new"]:
            target = out / name
            if target.is_file():
                step()
                target.unlink()
    previous = out / export.PREVIOUS
    for entry in sorted(previous.iterdir(), key=lambda e: e.name):
        step()
        os.replace(entry, out / entry.name)
    step()
    previous.rmdir()
    (out / export.JOURNAL).unlink()


def test_recovery_of_a_rollback_left_by_the_previous_scaf_version(capsys, tmp_path, exported_twice):
    """Every state a 134c3d6 rollback could stop in is brought back to the complete previous export."""
    import shutil
    out_a, run_b, expected_new = exported_twice
    old_tree, new_tree = _tree(out_a), _tree(expected_new)
    out = tmp_path / "left-by-134c3d6"
    old_names = sorted(old_tree)
    new_names = sorted(n for n in new_tree if n != "export.json") + ["export.json"]
    shared = set(old_names) & set(new_names)
    assert {"G0001.parquet", "export.json"} <= shared               # the reviewer's names exist in both
    cases = 0
    for moved in range(len(new_names) + 1):                          # forward failure after `moved` new files
        for stop_after in range(0, len(new_names) + len(old_names) + 2):
            if out.exists():
                shutil.rmtree(out)
            out.mkdir()
            (out / export.STAGING).mkdir()
            (out / export.PREVIOUS).mkdir()
            for name, data in old_tree.items():
                (out / export.PREVIOUS / name).write_bytes(data)    # all old files went to PREVIOUS
            for i, name in enumerate(new_names):
                place = out if i < moved else out / export.STAGING
                (place / name).write_bytes(new_tree[name])
            (out / export.JOURNAL).write_text(json.dumps(
                {"tool": "scaf", "phase": "new", "old": old_names, "new": new_names}))
            try:
                _rollback_as_of_134c3d6(out, stop_after)
            except KeyboardInterrupt:
                pass
            if (out / export.JOURNAL).exists():
                assert export.recover(out) == "rolled back"
            else:
                export.recover(out)
            assert _tree(out) == old_tree, (moved, stop_after)
            assert not any((out / n).exists() for n in (export.STAGING, export.PREVIOUS, export.JOURNAL))
            cases += 1
    assert cases > 40

    # The reviewer's exact state: G0001.parquet already back, export.json still in PREVIOUS.
    shutil.rmtree(out)
    out.mkdir()
    (out / export.PREVIOUS).mkdir()
    (out / export.STAGING).mkdir()
    for name, data in old_tree.items():
        place = out if name == "G0001.parquet" else out / export.PREVIOUS
        if name == "export.json" or name == "G0001.parquet":
            (place / name).write_bytes(data)
    (out / export.JOURNAL).write_text(json.dumps(
        {"tool": "scaf", "phase": "new", "old": ["G0001.parquet", "export.json"], "new": new_names}))
    for name in new_names:
        if name not in ("G0001.parquet", "export.json"):
            (out / export.STAGING / name).write_bytes(new_tree[name])
    assert export.recover(out) == "rolled back"
    assert (out / "G0001.parquet").read_bytes() == old_tree["G0001.parquet"]
    assert (out / "export.json").read_bytes() == old_tree["export.json"]
    scaf(capsys, "export", "--run", run_b, "--out", out, "--force")
    assert _comparable(_tree(out)) == _comparable(_tree(expected_new))
