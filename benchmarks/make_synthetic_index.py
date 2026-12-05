"""Write a searchable scaf index with D synthetic scaffolds.

    python benchmarks/make_synthetic_index.py --base-index idx10m --scaffolds 60000000 --out idx60m

The molecule generator saturates at a few hundred thousand distinct scaffolds,
far below the tens of millions the design sizes for. This tool fills that gap
for *search* benchmarks: every synthetic scaffold takes the fingerprint of a
real scaffold from --base-index and flips a few random bits, so ON-bit counts
and neighbourhood structure stay realistic. Keys are placeholders
("syn000000000042"), each scaffold has one member row, and there are no
catalog rows: the index can be searched and verified, but its compounds cannot
be exported. The manifest carries "synthetic": true.
"""

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from chemotype import chem, fpbits, keys, manifest
from chemotype.index import Index
from chemotype.index_build import DICT_FILE, POP_SLOTS, SHARD_FILES, dict_table

RANGE = 500_000
_G = {}


def key_of(counter: int) -> str:
    return f"syn{counter:012d}"


def route_range(args):
    """Shard of every key in [lo, hi): counters grouped by shard, plus offsets."""
    tmp, k, lo, hi = args
    shards = np.fromiter((keys.shard_of(chem.KIND_RING, key_of(c).encode()) for c in range(lo, hi)),
                         dtype=np.uint8, count=hi - lo)
    order = np.argsort(shards, kind="stable")
    np.save(tmp / f"range-{k:05d}.counters.npy", (order + lo).astype(np.uint32))
    np.save(tmp / f"range-{k:05d}.offsets.npy",
            np.concatenate(([0], np.cumsum(np.bincount(shards, minlength=keys.N_SHARDS)))).astype(np.int64))
    return hi - lo


def init_shard(base_path, tmp, out, n_ranges, flips_lo, flips_hi, seed):
    index = Index(base_path)
    base = np.concatenate([np.asarray(index.open_shard(s).words) for s in index.shard_ids])
    _G.update(base=base, tmp=Path(tmp), out=Path(out), n_ranges=n_ranges, flips=(flips_lo, flips_hi), seed=seed)


def build_shard(shard: int):
    tmp, out, base = _G["tmp"], _G["out"], _G["base"]
    parts = []
    for k in range(_G["n_ranges"]):
        offsets = np.load(tmp / f"range-{k:05d}.offsets.npy")
        counters = np.load(tmp / f"range-{k:05d}.counters.npy", mmap_mode="r")
        parts.append(np.array(counters[offsets[shard]:offsets[shard + 1]]))
    counters = np.concatenate(parts)          # ascending: fixed-width keys sort like their counters
    n = len(counters)
    if n == 0:
        return shard, None
    rng = np.random.default_rng(_G["seed"] * 1000 + shard)
    words = base[rng.integers(0, len(base), n)].copy()
    lo, hi = _G["flips"]
    flips = rng.integers(lo, hi + 1, n)
    for j in range(hi):
        rows = np.flatnonzero(flips > j)
        bit = rng.integers(0, fpbits.FP_BITS, len(rows))
        words[rows, bit >> 6] ^= np.uint64(1) << (bit & 63).astype(np.uint64)
    on_bits = fpbits.popcount_rows(words)
    empty = np.flatnonzero(on_bits == 0)
    words[empty, 0] |= np.uint64(1)
    on_bits[empty] = 1
    fp_order = np.lexsort((np.arange(n), on_bits))
    popstart = np.zeros((len(chem.KINDS), POP_SLOTS), dtype="<u8")
    popstart[1, :POP_SLOTS - 1] = np.searchsorted(on_bits[fp_order], np.arange(POP_SLOTS - 1), "left")
    popstart[1, POP_SLOTS - 1] = n
    sdir = out / "shards" / keys.shard_name(shard)
    sdir.mkdir(parents=True, exist_ok=True)
    manifest.write_arrow_atomic(dict_table(np.ones(n, dtype=np.int8), [key_of(int(c)) for c in counters],
                                           np.ones(n, dtype=np.uint64), on_bits), sdir / DICT_FILE)
    manifest.write_bytes_atomic(sdir / "fp.bin", np.ascontiguousarray(words[fp_order]).tobytes())
    manifest.write_bytes_atomic(sdir / "fp_lid.bin", fp_order.astype("<u4").tobytes())
    manifest.write_bytes_atomic(sdir / "popstart.bin", popstart.tobytes())
    manifest.write_bytes_atomic(sdir / "members.bin", counters.astype("<u4").tobytes())
    manifest.write_bytes_atomic(sdir / "offsets.bin", np.arange(n + 1, dtype="<u8").tobytes())
    return shard, {"n_keys": n, "n_rows": n,
                   "files": {name: manifest.sha256_file(sdir / name) for name in SHARD_FILES}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-index", required=True)
    ap.add_argument("--scaffolds", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flips", default="4,12", help="min,max random bit flips per synthetic fingerprint")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.scaffolds > 1 << 32:
        sys.exit("at most 2**32 scaffolds")
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists")
    base = manifest.load_manifest(a.base_index, "index")
    tmp = out / "_tmp"
    tmp.mkdir(parents=True)
    flips_lo, flips_hi = (int(x) for x in a.flips.split(","))
    ranges = [(tmp, k, lo, min(lo + RANGE, a.scaffolds)) for k, lo in enumerate(range(0, a.scaffolds, RANGE))]
    with ProcessPoolExecutor(a.workers) as pool:
        total = sum(pool.map(route_range, ranges, chunksize=4))
    with ProcessPoolExecutor(a.workers, initializer=init_shard,
                             initargs=(a.base_index, str(tmp), str(out), len(ranges), flips_lo, flips_hi, a.seed)) as pool:
        shards = {keys.shard_name(s): entry for s, entry in pool.map(build_shard, range(keys.N_SHARDS)) if entry}
    shutil.rmtree(tmp)
    assert total == a.scaffolds == sum(e["n_keys"] for e in shards.values())
    manifest.publish(out, {
        "artifact": "index",
        "synthetic": True,
        "digest": manifest.digest_obj(["synthetic", base["digest"], a.scaffolds, a.flips, a.seed]),
        "chem": base["chem"],
        "inputs": [],
        "chunk_rows": 0,
        "chunks": [],
        "row_id_dtype": "uint32",
        "n_shards": keys.N_SHARDS,
        "shards": shards,
        "counts": {"input_rows": a.scaffolds, "ring_rows": a.scaffolds, "acyclic_rows": 0, "rejected_rows": 0,
                   "rejected_by_reason": {r: 0 for r in chem.REJECT_REASONS}, "valid_rows": a.scaffolds,
                   "unique_scaffolds": a.scaffolds, "unique_ring_scaffolds": a.scaffolds,
                   "unique_acyclic_scaffolds": 0},
    })
    print(json.dumps({"out": str(out), "scaffolds": a.scaffolds, "shards": len(shards), "flips": a.flips}))


if __name__ == "__main__":
    main()
