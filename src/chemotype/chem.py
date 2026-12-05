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

The Murcko scaffold is computed here (:func:`murcko_scaffold`) rather than with
``MurckoScaffold.GetScaffoldForMol``: that helper goes through RDKit's
``MurckoDecompose``, which fails with "bad any cast" in some RDKit builds
(reported for the macOS arm64 wheel). The two give identical scaffolds; the
test suite compares them on several thousand real molecules wherever the RDKit
helper works.
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator

from . import fpbits
from .errors import ScafError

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


def murcko_scaffold(mol):
    """Murcko scaffold of a sanitized molecule: ring systems, the linkers between
    them, and atoms double-bonded to either. Same result as RDKit's
    ``MurckoScaffold.GetScaffoldForMol``.

    Atoms outside rings are pruned from the leaves inwards, which leaves exactly
    the rings and the chains joining them. A pruned atom that is double-bonded to
    a kept atom stays (exocyclic C=O and the like). Where a substituent is cut
    off, the kept atom is repaired the way RDKit does it: an aromatic heteroatom
    gets an explicit hydrogen ([nH]); an atom with fixed hydrogens or a chiral
    tag goes back to implicit hydrogens without chirality.
    """
    n = mol.GetNumAtoms()
    rings = mol.GetRingInfo()
    in_ring = [rings.NumAtomRings(i) > 0 for i in range(n)]
    neighbours = [[a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()] for i in range(n)]
    keep = [True] * n
    degree = [len(x) for x in neighbours]
    stack = [i for i in range(n) if not in_ring[i] and degree[i] <= 1]
    while stack:
        i = stack.pop()
        if not keep[i]:
            continue
        keep[i] = False
        for j in neighbours[i]:
            if keep[j]:
                degree[j] -= 1
                if not in_ring[j] and degree[j] <= 1:
                    stack.append(j)
    rw = Chem.RWMol(mol)
    remove = []
    for i in range(n):
        if keep[i]:
            continue
        gone = True
        for j in neighbours[i]:
            if not keep[j]:
                continue
            kept = rw.GetAtomWithIdx(j)
            if rw.GetBondBetweenAtoms(i, j).GetBondType() == Chem.BondType.DOUBLE:
                gone = False
                break
            if kept.GetIsAromatic() and kept.GetAtomicNum() != 6:
                kept.SetNumExplicitHs(1)
            elif kept.GetNoImplicit() or kept.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                kept.SetNoImplicit(False)
                kept.SetNumExplicitHs(0)
                kept.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if gone:
            remove.append(i)
    for i in sorted(remove, reverse=True):
        rw.RemoveAtom(i)
    scaffold = rw.GetMol()
    scaffold.ClearComputedProps()
    scaffold.UpdatePropertyCache()
    Chem.GetSymmSSSR(scaffold)
    return scaffold


def scaffold_key(smiles: str) -> Normalized:
    """Steps 1-5: classify one SMILES and derive its search key (no fingerprint)."""
    status, parent = _search_copy(smiles)
    if status != OK:
        return Normalized(status)
    try:
        scaffold = murcko_scaffold(parent)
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
        # The ring-membership switch has to be given to the atom-invariant generator: the
        # includeRingMembership argument of GetMorganGenerator alone changes nothing in
        # this RDKit. With the default (true) the fingerprints are the same either way.
        self._gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=cfg["radius"],
            fpSize=cfg["fp_size"],
            countSimulation=cfg["count_simulation"],
            includeChirality=cfg["include_chirality"],
            useBondTypes=cfg["use_bond_types"],
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganAtomInvGen(
                includeRingMembership=cfg["include_ring_membership"]),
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


# (SMILES, kind, key) that every working installation must reproduce.
_SELF_CHECK = (
    ("Cc1ccccc1", KIND_RING, "c1ccccc1"),
    ("CCc1ccc(Oc2ncccc2C)cc1", KIND_RING, "c1ccc(Oc2ccccn2)cc1"),
    ("O=C1CCCCC1C", KIND_RING, "O=C1CCCCC1"),
    ("Cn1cccc1", KIND_RING, "c1cc[nH]c1"),
    ("[Na+].CC(=O)[O-]", KIND_ACYCLIC, "CC(=O)[O-]"),
)
_checked: set[str] = set()


def self_check(fingerprint: dict | None = None) -> None:
    """Fail loudly if RDKit cannot run the chemistry profile on this machine.

    Row-level failures are recorded as COMPUTE_ERROR and processing goes on, which
    is right for the odd strange molecule but would turn a broken RDKit build into
    an "empty but successful" result. This check runs known molecules through the
    same steps without swallowing errors, once per process and fingerprint setting.
    """
    cfg = dict(DEFAULT_FINGERPRINT)
    cfg.update(fingerprint or {})
    token = repr(sorted(cfg.items()))
    if token in _checked:
        return
    hint = ("RDKit as installed here cannot be used. Use the Docker image, or an RDKit build for "
            "this platform that passes `scaf doctor`.")
    try:
        chemistry = Chemistry(cfg)
        for smiles, kind, key in _SELF_CHECK:
            status, parent = _search_copy(smiles)
            if status != OK:
                raise RuntimeError(f"{smiles!r} was classified {status}")
            scaffold = murcko_scaffold(parent)
            got = (KIND_RING, Chem.MolToSmiles(scaffold)) if scaffold.GetNumAtoms() \
                else (KIND_ACYCLIC, Chem.MolToSmiles(parent))
            if got != (kind, key):
                raise RuntimeError(f"{smiles!r} gave {got}, expected {(kind, key)}")
            mol = Chem.MolFromSmiles(key)
            bits = chemistry._gen.GetFingerprintAsNumPy(mol)
            if not bits.any() or sorted(chemistry._gen.GetFingerprint(mol).GetOnBits()) != \
                    fpbits.onbits_from_bytes(fpbits.pack_bitvector(bits)):
                raise RuntimeError(f"fingerprint of {key!r} is empty or inconsistent")
        if cfg == DEFAULT_FINGERPRINT:
            x = int.from_bytes(chemistry.fingerprint("c1ccccc1"), "little")
            y = int.from_bytes(chemistry.fingerprint("c1ccncc1"), "little")
            common = (x & y).bit_count()
            if x.bit_count() != 3 or 3 * common != x.bit_count() + y.bit_count() - common:
                raise RuntimeError("benzene/pyridine do not give the known fingerprints (3 bits, Tanimoto 1/3)")
    except ScafError:
        raise
    except Exception as exc:
        raise ScafError("CHEMISTRY_BROKEN",
                        f"RDKit {rdkit_version()} failed the chemistry self-check: {type(exc).__name__}: {exc}",
                        hint=hint) from exc
    _checked.add(token)
