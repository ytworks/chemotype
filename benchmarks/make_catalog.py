"""Generate a synthetic external catalog and a seed list (deterministic).

    python benchmarks/make_catalog.py --rows 100000000 --seeds 5000 --files 16 --out /data/bench

Writes ext-NN.tsv, seeds.tsv and catalog.json. Molecules come from the same
combinatorial generator the test suite uses (tests/molgen.py): ring systems
joined by linkers, some acyclic molecules, salts and a few percent of invalid
rows. Scaffold diversity saturates in the hundreds of thousands, so this
exercises row volume, not scaffold volume (see make_synthetic_index.py).
"""

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import molgen  # noqa: E402


def write_part(args):
    path, seed, first_id, rows = args
    rng = random.Random(seed)
    with open(path, "w") as f:
        f.write("source_id\tvendor_id\tsmiles\n")
        buf = []
        for i in range(rows):
            buf.append(f"gen\tV{first_id + i}\t{molgen.molecule(rng)}\n")
            if len(buf) == 100_000:
                f.write("".join(buf))
                buf = []
        f.write("".join(buf))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=5000)
    ap.add_argument("--files", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = a.rows // a.files
    jobs = []
    for k in range(a.files):
        rows = per if k < a.files - 1 else a.rows - per * (a.files - 1)
        jobs.append((str(out / f"ext-{k:02d}.tsv"), a.seed * 1000 + k, k * per, rows))
    with ProcessPoolExecutor(min(a.files, 32)) as pool:
        list(pool.map(write_part, jobs))
    with open(out / "seeds.tsv", "w") as f:
        f.write("seed_id\tsmiles\n")
        for i, smiles in enumerate(molgen.molecules(77, a.seeds)):
            f.write(f"S{i}\t{smiles}\n")
    (out / "catalog.json").write_text(json.dumps({"files": [{"path": f"ext-{k:02d}.tsv"} for k in range(a.files)]}))
    print(json.dumps({"rows": a.rows, "files": a.files, "seeds": a.seeds, "out": str(out)}))


if __name__ == "__main__":
    main()
