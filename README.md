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
| GPU (CuPy, CUDA 12) | `docker build -t chemotype:gpu --build-arg VARIANT=gpu .` then `docker run --gpus '"device=0"' ... chemotype:gpu search --engine gpu ...` |
| GPU tests | `docker build -t chemotype:gpu-test --build-arg VARIANT=gpu --target test . && docker run --rm --gpus '"device=0"' chemotype:gpu-test` |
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

GPU engine, measured on NVIDIA RTX PRO 6000 Blackwell (one device, driver 595.112.07,
CuPy 14.2, CUDA 12.9 wheels):

- The full suite passes in the GPU test image with `--gpus` (122 passed, 2 skipped; the two
  skipped tests only apply when no device is present). That includes the device kernel
  against the CPU kernel, the device-side group maximum, recovery from a real
  out-of-memory error, and `search --engine gpu` byte-identical to `--engine cpu`.
- Kernel throughput: about 6 billion pairs/s on one GPU against 11 million pairs/s on one
  CPU core (4,000,000 synthetic fingerprints x 1,024 references, every pair scored).
- End to end on the 10 M-row index above (750 M possible pairs) the GPU engine took about
  5 s and the CPU engine about 3.9 s: at this size start-up and per-shard I/O dominate, so
  the GPU does not pay off yet. It has not been measured end to end at larger sizes.
- The engine uses one device.

Not verified:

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
