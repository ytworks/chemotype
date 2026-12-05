"""Compare scaf's CPU kernel with FPSim2 on the same scaffolds and queries.

    pip install fpsim2
    python benchmarks/compare_fpsim2.py --index idx --queries q --threshold 0.75 --out /tmp/fpsim2

Both search every reference scaffold of the queries directory against every
RING scaffold of the index with a Tanimoto threshold on binary Morgan
fingerprints (radius 2, 2048 bits), single-threaded. FPSim2 generates its own
fingerprints from the scaffold SMILES and searches one query at a time; scaf
scores all references in one pass. Hit counts are reported for both so that a
difference in the fingerprints would be visible.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from chemotype import fpbits, kernel_cpu
from chemotype.index import Index
from chemotype.threshold import Threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--threshold", default="0.75")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-queries", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    index = Index(a.index)
    keys, words = [], []
    for shard_id in index.shard_ids:
        sh = index.open_shard(shard_id)
        d = sh.dictionary()
        lo, hi = sh.kind_range(1)
        lids = np.asarray(sh.fp_lid)[lo:hi]
        all_keys = d.column("key").to_pylist()
        keys += [all_keys[i] for i in lids]
        words.append(np.asarray(sh.words[lo:hi]))
    T = np.concatenate(words)
    table = pq.read_table(Path(a.queries) / "query_scaffolds.parquet").to_pylist()
    refs = [r for r in table if r["kind"] == "RING"]
    if a.max_queries:
        refs = refs[:a.max_queries]
    R = fpbits.words_from_list([r["fingerprint"] for r in refs])
    thr = Threshold.parse(a.threshold)
    result = {"scaffolds": len(keys), "queries": len(refs), "pairs": len(keys) * len(refs), "threshold": a.threshold}

    # ---- scaf: one pass, one core
    b = fpbits.popcount_rows(T)
    order = np.argsort(b, kind="stable")
    Ts, bs = np.ascontiguousarray(T[order]), b[order]
    ra = fpbits.popcount_rows(R)
    for name, func in (("scaf_native", kernel_cpu._native_hits if kernel_cpu._NATIVE else None),
                       ("scaf_numpy", kernel_cpu._numpy_hits)):
        if func is None:
            continue
        started = time.perf_counter()
        hits = func(Ts, bs, R, ra, thr)
        seconds = time.perf_counter() - started
        result[name] = {"seconds": round(seconds, 3), "hits": int(len(hits[0])),
                        "million_pairs_per_s": round(result["pairs"] / seconds / 1e6, 1)}
    result["scaf_kernel_variant"] = kernel_cpu.kernel_info().get("native_variant")

    # ---- FPSim2: its own database from the same SMILES, one query at a time, one core
    try:
        import FPSim2
        from FPSim2 import FPSim2Engine
        from FPSim2.io import create_db_file
    except Exception as exc:
        result["fpsim2"] = {"error": f"FPSim2 not importable: {exc}"}
        print(json.dumps(result))
        return
    db = out / "scaffolds.h5"
    if db.exists():
        db.unlink()
    started = time.perf_counter()
    create_db_file([[key, i] for i, key in enumerate(keys)], str(db), mol_format="smiles",
                   fp_type="Morgan", fp_params={"radius": 2, "fpSize": 2048})
    build_s = time.perf_counter() - started
    engine = FPSim2Engine(str(db))
    threshold = float(a.threshold)
    started = time.perf_counter()
    hits = 0
    for r in refs:
        hits += len(engine.similarity(r["reference_key"], threshold, n_workers=1))
    seconds = time.perf_counter() - started
    result["fpsim2"] = {"version": FPSim2.__version__, "build_db_s": round(build_s, 2),
                        "seconds": round(seconds, 3), "hits": int(hits),
                        "million_pairs_per_s": round(result["pairs"] / seconds / 1e6, 1)}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
