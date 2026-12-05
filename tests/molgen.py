"""Deterministic generator of varied, mostly valid SMILES for cross-checking the engines."""

import random

CORES = [
    "c1ccc({})cc1", "c1cc({})ccn1", "c1cnc({})nc1", "c1ccc2cc({})ccc2c1", "c1ccc2nc({})ccc2c1",
    "c1ccc2[nH]c({})cc2c1", "C1CCC({})CC1", "C1CCN({})CC1", "C1COCCN1{}", "c1cc({})sc1", "c1cc({})oc1",
    "c1cn({})cn1", "c1ccc2oc({})cc2c1", "c1ccc2sc({})nc2c1", "O=C1CCC({})CC1", "c1ccc({})nn1",
    "c1cnc({})cn1", "c1ccc({})cn1", "c1cc({})ncn1", "c1ccc2ncc({})cc2c1", "C1CCC2CC({})CCC2C1",
]
MIDDLES = [
    "c5ccc({})cc5", "c5ccc({})nc5", "c5cnc({})nc5", "C5CCC({})CC5", "N5CCN({})CC5", "c5ccc6cc({})ccc6c5",
    "c5cc({})sc5", "c5cc({})ccn5", "c5ccc6nc({})ccc6c5",
]
ENDS = [
    "c7ccccc7", "c7ccncc7", "c7cccnc7", "c7ccccn7", "c7ccc8ccccc8c7", "C7CCCCC7", "N7CCCCC7", "N7CCOCC7",
    "c7cccs7", "c7ccco7", "C7CC7", "c7cnccn7", "c7ncccn7", "n7cccc7", "c7ccc8ncccc8c7",
]
LINKERS = ["", "", "C", "CC", "O", "N", "C(=O)", "C(=O)N", "S(=O)(=O)", "OC", "NC(=O)", "C=C"]
TAILS = ["C", "CC", "O", "N", "F", "Cl", "Br", "C(F)(F)F", "C(=O)O", "C#N", "OC", "C(C)C", "N(C)C", "[N+](=O)[O-]"]
ACYCLIC = ["CCO", "CCC", "CCCC", "CC(C)O", "CC(=O)O", "CCN", "CCOC", "CC(C)(C)C", "NCCO", "OCCO", "CC#N",
           "CCCCCCCCCC", "CCCCCCCCCCC", "CCCCCCCCCCCC", "CC(=O)NC", "CS(C)(=O)=O", "C=CC", "CC=O", "ClCCl",
           "CCCCO", "CCCCN", "OC(=O)CCC(=O)O"]
JUNK = ["", "   ", "c1cc", "C(C)(C)(C)(C)(C)C", "[Na+]", "[Na+].[Cl-]", "not-a-smiles", "O", "N#N", "[He]"]
SALTS = [".[Na+]", ".Cl", ".[K+]", ".O", ".CC(=O)O"]


def molecule(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.04:
        return rng.choice(JUNK)
    if roll < 0.14:
        return rng.choice(ACYCLIC)
    core = rng.choice(CORES)
    depth = rng.random()
    if depth < 0.35:
        smiles = core.format(rng.choice(TAILS))
    elif depth < 0.75:
        smiles = core.format(rng.choice(LINKERS) + rng.choice(ENDS))
    else:
        smiles = core.format(rng.choice(LINKERS) + rng.choice(MIDDLES).format(rng.choice(LINKERS) + rng.choice(ENDS)))
    if rng.random() < 0.05:
        smiles += rng.choice(SALTS)
    return smiles


def molecules(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    return [molecule(rng) for _ in range(n)]
