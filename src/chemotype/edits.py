"""Optional single-edit rules applied to reference ring scaffolds.

``AROM_CH_N_1`` swaps exactly one atom, aromatic CH <-> aromatic N, and looks
the resulting scaffold key up by exact match. It never adds or removes atoms
or bonds, never applies twice, and never touches ``[nH]``.
"""

from __future__ import annotations

from rdkit import Chem

from . import chem

AROM_CH_N_1 = "AROM_CH_N_1"
RULES = (AROM_CH_N_1,)


def _six_ring_aromatic_atoms(mol) -> set[int]:
    atoms: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) == 6 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            atoms.update(ring)
    return atoms


def arom_ch_n_1(key: str) -> list[str]:
    """Keys reachable from ring scaffold ``key`` by one CH<->N swap, sorted, deduplicated.

    Eligible atoms sit in a six-membered aromatic ring as perceived by RDKit,
    have degree 2 and formal charge 0, and are either an aromatic carbon with
    exactly one hydrogen or an aromatic nitrogen with none. After the swap the
    molecule is re-sanitized (valence and aromaticity re-evaluated) and pushed
    through the normal key derivation; anything that fails is dropped.
    """
    mol = Chem.MolFromSmiles(key)
    if mol is None:
        return []
    out: set[str] = set()
    for idx in sorted(_six_ring_aromatic_atoms(mol)):
        atom = mol.GetAtomWithIdx(idx)
        if not atom.GetIsAromatic() or atom.GetDegree() != 2 or atom.GetFormalCharge() != 0:
            continue
        z, hs = atom.GetAtomicNum(), atom.GetTotalNumHs()
        if z == 6 and hs == 1:
            new_z = 7
        elif z == 7 and hs == 0:
            new_z = 6
        else:
            continue
        rw = Chem.RWMol(mol)
        target = rw.GetAtomWithIdx(idx)
        target.SetAtomicNum(new_z)
        target.SetNumExplicitHs(0)
        target.SetNoImplicit(False)
        try:
            Chem.SanitizeMol(rw)
            smiles = Chem.MolToSmiles(rw)
        except Exception:
            continue
        res = chem.scaffold_key(smiles)
        if res.status != chem.OK or res.kind != chem.KIND_RING or res.key == key:
            continue
        # The swap must not have changed the heavy-atom count (no fragment loss).
        product = Chem.MolFromSmiles(res.key)
        if product is None or product.GetNumAtoms() != mol.GetNumAtoms():
            continue
        out.add(res.key)
    return sorted(out, key=lambda s: s.encode("utf-8"))


_RULE_FUNCS = {AROM_CH_N_1: arom_ch_n_1}


def enumerate_edits(rule: str, key: str) -> list[str]:
    return _RULE_FUNCS[rule](key)
