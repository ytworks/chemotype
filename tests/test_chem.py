import pytest

from chemotype import chem, fpbits


def norm(chemistry, smiles):
    return chemistry.normalize(smiles)


def test_ring_scaffold_drops_side_chains(chemistry):
    for smiles in ["Cc1ccccc1", "Oc1ccccc1", "CCc1ccccc1", "c1ccccc1"]:
        res = norm(chemistry, smiles)
        assert (res.status, res.kind, res.key) == (chem.OK, chem.KIND_RING, "c1ccccc1")


def test_acyclic_molecules_use_the_whole_parent(chemistry):
    a, b = norm(chemistry, "CCC"), norm(chemistry, "CCO")
    assert a.kind == b.kind == chem.KIND_ACYCLIC
    assert a.key == "CCC" and b.key == "CCO" and a.key != b.key


def test_salt_parent_is_the_carbon_fragment(chemistry):
    res = norm(chemistry, "[Na+].CC(=O)[O-]")
    assert (res.kind, res.key) == (chem.KIND_ACYCLIC, "CC(=O)[O-]")  # charge kept


def test_no_carbon_is_out_of_scope(chemistry):
    assert norm(chemistry, "[Na+]").status == chem.OUT_OF_SCOPE
    assert norm(chemistry, "[Na+].[Cl-]").status == chem.OUT_OF_SCOPE


@pytest.mark.parametrize("smiles", ["", "   ", None])
def test_empty(chemistry, smiles):
    assert norm(chemistry, smiles).status == chem.EMPTY


def test_parse_and_sanitize_errors_are_distinct(chemistry):
    assert norm(chemistry, "c1cc").status == chem.PARSE_ERROR
    assert norm(chemistry, "C(C)(C)(C)(C)(C)C").status == chem.SANITIZE_ERROR


def test_atom_maps_isotopes_and_stereo_are_ignored(chemistry):
    plain = norm(chemistry, "c1ccccc1")
    assert norm(chemistry, "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1") == plain
    assert norm(chemistry, "[13cH]1ccccc1") == plain
    assert norm(chemistry, "[2H]c1ccccc1") == plain
    assert norm(chemistry, "C[C@H](N)C(=O)O") == norm(chemistry, "C[C@@H](N)C(=O)O")
    assert norm(chemistry, "C/C=C/C") == norm(chemistry, "C/C=C\\C")


def test_parent_tie_break_is_smallest_canonical_smiles(chemistry):
    # Two carbon fragments with the same heavy-atom count.
    assert norm(chemistry, "CCO.CCN").key == norm(chemistry, "CCN.CCO").key == "CCN"
    # The larger carbon fragment wins regardless of order.
    assert norm(chemistry, "CC.c1ccccc1").key == "c1ccccc1"


def test_fingerprint_packing_matches_rdkit_onbits(chemistry):
    for key in ["c1ccccc1", "c1ccncc1", "CCO", "O=C1CCc2ccccc2N1", "c1ccc2[nH]ccc2c1"]:
        fp = chemistry.fingerprint(key)
        assert len(fp) == fpbits.FP_BYTES
        onbits = chemistry.onbits(key)
        assert fpbits.onbits_from_bytes(fp) == sorted(onbits)
        assert fpbits.pack_onbits(onbits) == fp
        assert fpbits.popcount_bytes(fp) == len(onbits)
        words = fpbits.words_from_bytes(fp)
        for bit in onbits:  # little-endian uint64 word layout
            assert (int(words[0, bit // 64]) >> (bit % 64)) & 1


def test_benzene_pyridine_tanimoto_is_one_third(chemistry):
    x = int.from_bytes(chemistry.fingerprint("c1ccccc1"), "little")
    y = int.from_bytes(chemistry.fingerprint("c1ccncc1"), "little")
    c = (x & y).bit_count()
    assert 3 * c == x.bit_count() + y.bit_count() - c
