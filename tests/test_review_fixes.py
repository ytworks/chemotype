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
    # ... and after restoring the original, nothing of the replaced content is in the result.
    write(original)
    done = scaf(capsys, *argv, "--force") if kind == "parquet" else scaf(capsys, *argv)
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


def test_a_device_this_process_already_uses_is_not_somebody_elses(monkeypatch):
    nvml = [{"name": "X", "uuid": f"GPU-{i}", "memory_total_mb": 98304, "memory_used_mb": used,
             "utilization_percent": 0, "compute_processes": processes}
            for i, (used, processes) in enumerate([(5000, None), (5000, None), (5000, 1)])]
    monkeypatch.setattr(gpuinfo, "_nvml_devices", lambda: nvml)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(gpuinfo, "_HELD", {1, 2})
    devices = gpuinfo.visible_devices()
    assert [d["idle"] for d in devices] == [False, True, False]     # 2 has a foreign process NVML can see
    assert devices[1]["held_by_this_process"] is True
    assert gpuinfo.select_devices("auto", 2, devices) == [1]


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
