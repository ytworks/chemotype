"""Chemistry profile ``scaf-chem-v1``: SMILES -> (kind, canonical key) -> fingerprint.

The same code path is used for reference compounds, catalog rows and the
products of edit rules. The original SMILES is never modified; all of the
steps below run on a search-only copy.

1. parse with RDKit and sanitize (parse errors and sanitize errors are distinct)
2. zero every atom-map number and isotope, drop stereo, keep formal charges
   (no tautomer handling, no neutralization)
3. parent fragment: among disconnected components that contain carbon, the one
   with the most heavy atoms; ties go to the smallest canonical SMILES in
   UTF-8 byte order
4. ring systems: key = (RING, canonical SMILES of the Murcko scaffold)
5. no ring: key = (ACYCLIC, canonical SMILES of the whole parent)
6. fingerprint: binary Morgan, computed from the molecule parsed back from the
   key, so the fingerprint is a pure function of the key
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from . import fpbits

RDLogger.DisableLog("rdApp.*")

PROFILE = "scaf-chem-v1"

KIND_ACYCLIC = "ACYCLIC"
KIND_RING = "RING"
# Codes follow the string order of the names: comparing (code, key bytes) is the
# same as comparing (kind, canonical_key) as the spec requires.
KINDS = (KIND_ACYCLIC, KIND_RING)
KIND_CODE = {KIND_ACYCLIC: 0, KIND_RING: 1}

# Row outcomes. Exactly one applies to every input row.
OK = "OK"
EMPTY = "EMPTY"                    # missing or blank SMILES
PARSE_ERROR = "PARSE_ERROR"        # RDKit could not parse the string
SANITIZE_ERROR = "SANITIZE_ERROR"  # parsed, but chemically invalid
OUT_OF_SCOPE = "OUT_OF_SCOPE"      # valid, but no carbon-containing component
COMPUTE_ERROR = "COMPUTE_ERROR"    # scaffold/key/fingerprint computation anomaly
REJECT_REASONS = (EMPTY, PARSE_ERROR, SANITIZE_ERROR, OUT_OF_SCOPE, COMPUTE_ERROR)

DEFAULT_FINGERPRINT = {
    "type": "morgan",
    "radius": 2,
    "fp_size": fpbits.FP_BITS,
    "count_simulation": False,
    "include_chirality": False,
    "use_bond_types": True,
    "include_ring_membership": True,
}


def rdkit_version() -> str:
    return rdBase.rdkitVersion


@dataclass(frozen=True)
class Normalized:
    status: str
    kind: str | None = None
    key: str | None = None


def _search_copy(smiles: str):
    """Steps 1-3. Returns (status, parent molecule or None)."""
    if smiles is None or not smiles.strip():
        return EMPTY, None
    mol = Chem.MolFromSmiles(smiles.strip(), sanitize=False)
    if mol is None:
        return PARSE_ERROR, None
    try:
        Chem.SanitizeMol(mol)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
            atom.SetIsotope(0)
        Chem.RemoveStereochemistry(mol)
        mol = Chem.RemoveHs(mol)
        if mol.GetNumAtoms() == 0:
            frags = ()
        elif len(Chem.GetMolFrags(mol)) == 1:
            frags = (mol,)          # the common case: no copy per fragment
        else:
            frags = Chem.GetMolFrags(mol, asMols=True)
    except Exception:
        return SANITIZE_ERROR, None

    best = None
    best_rank = None
    for frag in frags:
        if not any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms()):
            continue
        if len(frags) == 1:
            return OK, frag
        rank = (-frag.GetNumHeavyAtoms(), Chem.MolToSmiles(frag).encode("utf-8"))
        if best_rank is None or rank < best_rank:
            best, best_rank = frag, rank
    if best is None:
        return OUT_OF_SCOPE, None
    return OK, best


def scaffold_key(smiles: str) -> Normalized:
    """Steps 1-5: classify one SMILES and derive its search key (no fingerprint)."""
    status, parent = _search_copy(smiles)
    if status != OK:
        return Normalized(status)
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(parent)
        if scaffold.GetNumAtoms() == 0:
            kind, key = KIND_ACYCLIC, Chem.MolToSmiles(parent)
        else:
            kind, key = KIND_RING, Chem.MolToSmiles(scaffold)
    except Exception:
        return Normalized(COMPUTE_ERROR)
    if not key:
        return Normalized(COMPUTE_ERROR)
    return Normalized(OK, kind, key)


class Chemistry:
    """One chemistry profile instance: key derivation plus fingerprinting.

    Create it once per process. Fingerprint results are memoized per key with a
    bounded cache because catalog scaffolds repeat heavily.
    """

    def __init__(self, fingerprint: dict | None = None, cache_size: int = 200_000):
        cfg = dict(DEFAULT_FINGERPRINT)
        cfg.update(fingerprint or {})
        self.fingerprint_config = cfg
        self._gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=cfg["radius"],
            fpSize=cfg["fp_size"],
            countSimulation=cfg["count_simulation"],
            includeChirality=cfg["include_chirality"],
            useBondTypes=cfg["use_bond_types"],
            includeRingMembership=cfg["include_ring_membership"],
        )
        self._cache_size = cache_size
        self._usable: dict[str, bool] = {}

    def fingerprint(self, key: str) -> bytes | None:
        """256-byte fingerprint of a key, or None if it cannot be computed.

        None also covers the anomaly of a fingerprint with no ON bit.
        """
        mol = Chem.MolFromSmiles(key)
        if mol is None:
            return None
        try:
            bits = self._gen.GetFingerprintAsNumPy(mol)
        except Exception:
            return None
        if not bits.any():
            return None
        return fpbits.pack_bitvector(bits)

    def onbits(self, key: str) -> list[int] | None:
        """ON bits straight from RDKit's GetOnBits (used to cross-check the packing)."""
        mol = Chem.MolFromSmiles(key)
        if mol is None:
            return None
        return list(self._gen.GetFingerprint(mol).GetOnBits())

    def key_is_usable(self, key: str) -> bool:
        """True when the key yields a non-empty fingerprint (memoized)."""
        hit = self._usable.get(key)
        if hit is None:
            hit = self.fingerprint(key) is not None
            if len(self._usable) >= self._cache_size:
                self._usable.clear()
            self._usable[key] = hit
        return hit

    def normalize(self, smiles: str) -> Normalized:
        """Full row classification: steps 1-5 plus the fingerprint sanity check."""
        res = scaffold_key(smiles)
        if res.status == OK and not self.key_is_usable(res.key):
            return Normalized(COMPUTE_ERROR)
        return res
