# chemotype

`scaf` — scaffold clustering and similarity search for large SMILES catalogs.

Give it a few thousand reference compounds and an external catalog of tens of millions to
a billion enumerated 2D structures. It groups the references by scaffold similarity and
returns, per group, every external compound whose scaffold belongs to it, together with
the reason: identical scaffold, fingerprint similarity above a threshold, or one allowed
atom swap.

It is a batch CLI designed to be driven by programs and AI agents: one JSON object on
stdout, stable error codes, no prompts, resumable, deterministic. See [AGENTS.md](AGENTS.md)
for the operating contract, or run `scaf describe`.

## Quick start (Docker)

```sh
docker build -t chemotype .

cd examples
alias scaf='docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data chemotype'

scaf cluster --seeds seeds.tsv --out queries
scaf build   --catalog catalog.json --out index
scaf search  --queries queries --index index --config run.yml --out run
scaf export  --run run --level groups --out counts
scaf export  --run run --level compounds --format tsv --out hits
cat hits/G0001.tsv
```

The example is the one from the design document: reference toluene, external phenol,
ethylbenzene, pyridine and cyclohexane, threshold 0.75 with the CH↔N rule enabled. Phenol
and ethylbenzene match by identical scaffold, pyridine by one edit (Tanimoto 1/3),
cyclohexane does not match.

`--user` makes the files in the mounted directory yours; the image otherwise runs as an
unprivileged `scaf` user.

### Images

| Build | Command |
|---|---|
| CPU | `docker build -t chemotype .` |
| GPU (CuPy, CUDA 12) | `docker build -t chemotype:gpu --build-arg VARIANT=gpu .` then `docker run --gpus all ... chemotype:gpu search --engine gpu ...` |
| Tests | `docker build -t chemotype:test --target test . && docker run --rm chemotype:test` |

Without Docker: `pip install .` (Python ≥ 3.10; add `.[gpu]` for CuPy).

## Commands

| Command | Purpose |
|---|---|
| `scaf cluster` | reference compounds → scaffold groups (`queries/`) |
| `scaf build` | external catalog → persistent scaffold index (`index/`), for repeated searches |
| `scaf search` | search an index with a queries directory (`run/`) |
| `scaf scan` | search raw external files once, no index (`run/`) |
| `scaf export` | counts per group, hit scaffolds, or all matching compounds |
| `scaf verify` | consistency checks on any directory scaf created |
| `scaf inspect` | what a directory contains, without reading the data |
| `scaf init` | template `chem.yml`, `run.yml`, `catalog.json` |
| `scaf describe` | machine-readable reference of all of the above |

## How it works

1. **Normalize** each SMILES with RDKit on a search-only copy: drop atom maps, isotopes and
   stereo, keep charges, take the largest carbon-containing fragment.
2. **Key**: the canonical Murcko scaffold (`RING`), or the whole parent for molecules
   without rings (`ACYCLIC`). The two kinds are never compared with each other.
3. **Fingerprint**: binary Morgan, radius 2, 2048 bits, computed once per unique key.
4. **Cluster** the reference scaffolds with a deterministic Butina variant (threshold 0.65).
5. **Adopt** an external scaffold into a group when it is identical to a reference of the
   group, or its maximum Tanimoto over the group's references reaches the search threshold
   (0.75), or an enabled edit rule produces it from one of them. All decisions use exact
   integer arithmetic on bit counts; scores are stored as unreduced fractions.

`build` deduplicates the catalog into unique scaffolds across 256 shards, so a search
compares references against unique scaffolds (not rows) and prunes by ON-bit count.
`scan` instead keeps the references in an inverted index over fingerprint bits and reads
the external files once. Both produce the same run directory.

## Status

Implemented and tested: stages 1 and 2 of the design (chemistry, clustering, persistent
index, single-pass scan, export, verification, resume) on CPU, with an all-pairs reference
engine that every other path is tested against.

Measured on one 128-thread host with generated molecules and 2,370 reference scaffolds
(one run each, default settings; a sanity check, not a tuned benchmark):

| External rows | Unique scaffolds | `build` | `search` | `scan` | `export` (all compounds) |
|---|---|---|---|---|---|
| 1,000,000 | 153,161 | 9.6 s | 3.1 s | 9.4 s | 4.5 s for 1.1 M rows |
| 10,000,000 | 320,708 | 51 s | 3.4 s | 54 s | 37 s for 11.2 M rows |

`search` and `scan` returned identical hits at both sizes, and `verify --deep` passed.

Not verified:

- **The CuPy GPU kernel has not been run on a real GPU.** Its tiling, device-side group
  maximum, out-of-memory retry and CPU fallback are tested against the CPU kernel through
  a NumPy stand-in, and both CUDA kernel bodies were compiled as plain C++ and checked
  against brute force. Run `docker run --rm --gpus all chemotype:gpu-test` (the `test`
  target built with `VARIANT=gpu`) on a GPU host to execute the three device tests.
- Scale beyond 10 M rows, real vendor catalogs, and the comparison with FPSim2.
- The thresholds (0.65 / 0.75) are starting values; chemical precision/recall on known
  series has not been evaluated.

## Development

```sh
docker build -t chemotype:test --target test .
docker run --rm chemotype:test                      # full suite
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/work/src \
  -v "$PWD":/work -w /work chemotype:test python -m pytest -p no:cacheprovider   # live tree
```

License: Apache-2.0.
