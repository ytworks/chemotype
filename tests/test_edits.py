from chemotype import edits


def test_benzene_and_pyridine_are_one_swap_apart():
    assert edits.arom_ch_n_1("c1ccccc1") == ["c1ccncc1"]
    assert "c1ccccc1" in edits.arom_ch_n_1("c1ccncc1")


def test_pyrazine_is_not_one_swap_from_benzene():
    assert "c1cnccn1" not in edits.arom_ch_n_1("c1ccccc1")
    # ... but it is one swap from pyridine, which is why a double swap must be excluded.
    assert "c1cnccn1" in edits.arom_ch_n_1("c1ccncc1")


def test_pyridine_products():
    assert set(edits.arom_ch_n_1("c1ccncc1")) == {"c1ccccc1", "c1ccnnc1", "c1cncnc1", "c1cnccn1"}


def test_nh_and_five_rings_are_untouched():
    assert edits.arom_ch_n_1("c1cc[nH]c1") == []
    products = edits.arom_ch_n_1("c1ccc2[nH]ccc2c1")  # indole: only the benzo ring CH atoms
    assert products and all("[nH]" in p for p in products)
    assert len(products) == 4


def test_non_aromatic_and_acyclic_have_no_products():
    assert edits.arom_ch_n_1("C1CCCCC1") == []
    assert edits.arom_ch_n_1("CCO") == []


def test_fusion_and_substituted_atoms_are_skipped():
    # Naphthalene: 8 CH atoms, 2 distinct products by symmetry; fusion carbons have degree 3.
    assert len(edits.arom_ch_n_1("c1ccc2ccccc2c1")) == 2
