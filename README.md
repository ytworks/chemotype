# chemotype

`scaf` — scaffold clustering and similarity search for large SMILES catalogs.
([日本語ガイド](README.ja.md))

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

scaf doctor                                   # versions, CPU kernel, GPUs, built-in self-test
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
| GPU (CuPy, CUDA 12 wheels) | `docker build -t chemotype:gpu --build-arg VARIANT=gpu .` |
| Tests | `docker build -t chemotype:test --target test . && docker run --rm chemotype:test` |
| GPU tests | `docker build -t chemotype:gpu-test --build-arg VARIANT=gpu --target test . && docker run --rm --gpus '"device=0"' chemotype:gpu-test` |

GPU use: `docker run --rm --gpus '"device=0,1"' --user "$(id -u):$(id -g)" -v "$PWD":/data chemotype:gpu search --engine gpu --gpu-count 2 ...`

Without Docker: `pip install .` (Python ≥ 3.10; add `.[gpu]` for CuPy). With a C compiler
present the native CPU kernel is built; without one scaf falls back to a NumPy kernel
(`scaf doctor` tells you which is active).

## Commands

| Command | Purpose |
|---|---|
| `scaf doctor` | check the installation: versions, CPU kernel, GPUs and their use, built-in example |
| `scaf cluster` | reference compounds → scaffold groups (`queries/`) |
| `scaf build` | external catalog → persistent scaffold index (`index/`), for repeated searches |
| `scaf search` | search an index with a queries directory (`run/`); `--engine cpu | gpu | auto | reference` |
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

Search engines, all writing byte-identical tables:

- **cpu** (default): a small C kernel (AVX-512 VPOPCNTDQ / AVX2 / POPCNT / generic, picked at
  run time, cache-blocked), one process per worker.
- **gpu**: CUDA kernels through CuPy, one process per device; only idle devices are taken
  automatically.
- **auto**: whichever is estimated to finish first.
- **reference**: an all-pairs oracle used by the tests.

## Measured

One host: 2 × 32 cores / 128 threads with AVX-512, NVIDIA RTX PRO 6000 Blackwell GPUs.
Generated molecules; the scripts are in `benchmarks/`.

**Design-scale search** — 60,000,000 scaffolds × 1,109 reference scaffolds (66.5 billion
pairs, 272,013 group–scaffold hits), synthetic index, 30 runs each after one warm-up, whole
CLI invocation including start-up and writing results:

| Engine | p50 | p95 |
|---|---|---|
| cpu, 128 workers | 3.37 s | 3.46 s |
| gpu, 1 device | 5.91 s | 6.23 s |
| gpu, 2 devices | 4.61 s | 4.72 s |

The design's provisional target for this case is p95 ≤ 60 s. On this host the CPU engine
is as fast as two GPUs; with fewer or older cores the GPU engine is the faster one, and
`--engine auto` chooses.

**Kernels** — pairs scored per second: native CPU kernel 197 million per core
(AVX-512; 51 million with POPCNT only; NumPy fallback 11 million); GPU kernel 13 billion per
device.

**Against FPSim2 0.7.5** — 320,693 scaffolds × 2,348 queries at 0.75, one thread each, same
22,617 hits: scaf native kernel 2.5 s, FPSim2 14.5 s (it searches one query at a time),
scaf NumPy fallback 39 s.

**Whole pipeline at 100,000,000 rows** (16 TSV files, 2,370 reference scaffolds, one run):

| Step | Time | Rate | Notes |
|---|---|---|---|
| `build` | 494 s | 207,000 rows/s | 322,000 scaffolds; index 1.6 GB; temp disk 3.2 GB; peak memory 178 MB (main), 437 MB (worker) |
| `search` (cpu / gpu) | 1.3 s / 3.1 s | | 24,610 hits; byte-identical |
| `scan` | 482 s | 212,000 rows/s | same hits as `search` |
| `export`, all compounds | 135 s | 826,000 rows/s | 111.8 million rows, 886 MB of Parquet |
| `verify --deep` (index) | 8 s | | all checks pass |

`build` and `scan` are bound by RDKit (about 2,900 molecules per second per core).

## Verification

- The test suite runs in the images above. It covers the worked example of the design;
  agreement of `search` (cpu, gpu, reference) and `scan` (inverted, block, auto) on groups,
  reasons, maximum fractions, tie-breaks and exported rows; the native kernel against the
  NumPy kernel for every instruction-set variant; threshold boundaries and ties;
  interrupt/resume (fault injection, SIGTERM, a full disk) byte-identical to an
  uninterrupted run; input edge cases; one million rows on a single scaffold.
- On a real GPU: the device kernel equals the CPU kernel pair for pair, recovers from a
  real out-of-memory error, runs on two devices, and `search --engine gpu` is
  byte-identical to `--engine cpu`.

Platforms: everything above was run on Linux x86-64 (the Docker images). The scaffold
extraction no longer goes through RDKit's `MurckoDecompose`, which a reviewer found failing
with "bad any cast" in the macOS arm64 wheel of the pinned RDKit; the replacement gives
identical scaffolds on Linux (tested on several thousand real molecules) but has not been
run on macOS by the author. On any platform, `scaf doctor` and every command that reads
molecules run a chemistry self-check first and stop with `CHEMISTRY_BROKEN` rather than
produce an empty result.

Not done here, because it needs data this repository does not have: runs on real vendor
catalogs, and the chemical evaluation of the thresholds (precision/recall on known
series). The thresholds 0.65 / 0.75 are the design's starting values.

## Development

```sh
docker build -t chemotype:test --target test .
docker run --rm chemotype:test                      # full suite
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/work/src \
  -v "$PWD":/work -w /work chemotype:test python -m pytest -p no:cacheprovider   # live tree
```

Benchmarks: `benchmarks/make_catalog.py` (generated catalog), `make_synthetic_index.py`
(design-scale index for search), `bench.py` (repeated timing, p50/p95),
`compare_fpsim2.py`.

License: Apache-2.0.
