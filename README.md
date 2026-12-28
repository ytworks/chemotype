# chemotype

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![RDKit 2026.09.3](https://img.shields.io/badge/RDKit-2026.09.3-green.svg)

English | [日本語](README.ja.md)

**`scaf`** groups reference compounds by scaffold and finds every compound in a large
external catalog whose scaffold belongs to one of those groups — and tells you why it
matched.

Give it a few thousand reference structures (SMILES) and a catalog of tens of millions or
more enumerated 2D structures. `scaf` clusters the references by Murcko-scaffold
similarity, then returns for each group every external compound whose scaffold is
identical to a reference of the group, similar to one of them above a Tanimoto threshold,
or one allowed atom swap away. Each hit carries its reasons and an exact score.

`scaf` is a batch command-line tool built to be driven by scripts, pipelines and AI agents:
one JSON object on stdout, stable error codes, no prompts, resumable, deterministic.

## Features

- **Scaffold grouping of references** — deterministic Butina clustering on Murcko scaffolds
  (Morgan radius 2, 2048 bits).
- **Explainable hits** — every adopted scaffold is labelled `IDENTITY`, `SIMILARITY` and/or
  `ONE_EDIT` (benzene ↔ pyridine), with the Tanimoto score as an exact integer fraction and
  the reference that gave it.
- **Built for large catalogs** — build a persistent scaffold index once and search it
  repeatedly, or scan raw files in a single pass. Measured on 100 million rows (see
  [Performance](#performance)).
- **CPU and GPU engines with identical output** — a native C kernel (AVX-512 / AVX2 / POPCNT,
  chosen at run time) or CUDA through CuPy; all engines write byte-identical tables.
- **Safe to automate** — machine-readable results and errors, `--force` that never deletes
  foreign files, interrupted runs resume, inputs are checksummed, results are reproducible
  byte for byte. A self-test (`scaf doctor`) checks the installation end to end.
- **Docker images** for CPU and GPU, running as an unprivileged user.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [How it works](#how-it-works)
- [What the matching means (and does not)](#what-the-matching-means-and-does-not)
- [Performance](#performance)
- [Development](#development)
- [Contributing](#contributing) · [License](#license)

## Installation

### Docker (recommended)

```sh
git clone https://github.com/ytworks/chemotype.git
cd chemotype
docker build -t chemotype .                                # CPU image
docker build -t chemotype:gpu --build-arg VARIANT=gpu .    # GPU image (CuPy, CUDA 12)
```

The GPU image needs an NVIDIA driver that supports CUDA 12 and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
(`docker run --gpus ...`). The CUDA runtime itself comes from CuPy's wheels.

### pip

Python 3.11 or newer (the pinned RDKit has no wheels for 3.10):

```sh
git clone https://github.com/ytworks/chemotype.git
cd chemotype
pip install .           # CPU
pip install ".[gpu]"    # + CuPy for the GPU engine (CUDA 12)
```

This installs the commands `scaf` and `chemotype` (the same CLI). RDKit is pinned
(`rdkit==2026.9.3`) because its version is part of the chemistry digest: queries and
indexes made with different RDKit versions are refused together.

With a C compiler present, the native CPU kernel is built; without one the install still
succeeds and `scaf` falls back to a slower NumPy kernel. `scaf doctor` shows which is
active.

### Supported platforms

- **Linux x86-64**: tested — the Docker images, and `pip install .` with Python 3.11, 3.12
  and 3.13.
- **macOS**: not tested. Scaffolds are extracted without RDKit's `MurckoDecompose`, which
  a reviewer saw fail in the macOS arm64 wheel of the pinned RDKit, and every command that
  reads molecules first runs a chemistry self-check that stops with `CHEMISTRY_BROKEN`
  instead of producing a wrong or empty result.
- **Windows**: not supported (the CLI uses the Unix-only `resource` module). Use Docker or
  WSL.

### Check the installation

```sh
scaf doctor
```

It reports versions, the CPU kernel, every visible GPU with its current use, and runs a
built-in example end to end (on the GPU too, when one is usable, checking that the result
is byte-identical to the CPU's). Run it first on any new machine.

## Quick start

The [`examples/`](examples) directory holds a tiny data set: reference toluene; external
phenol, ethylbenzene, pyridine and cyclohexane; search threshold 0.75 with the
benzene ↔ pyridine edit rule enabled.

```sh
cd examples
alias scaf='docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data chemotype'

scaf cluster --seeds seeds.tsv --out queries                     # group the references
scaf build   --catalog catalog.json --out index                  # index the external catalog
scaf search  --queries queries --index index --config run.yml --out run
scaf export  --run run --level groups --out counts               # counts per group first
scaf export  --run run --level compounds --format tsv --out hits
cat hits/G0001.tsv
```

(`--user` makes the files written into the mounted directory yours. With a pip install,
drop the alias.)

`hits/G0001.tsv` (columns abridged):

| vendor_id | original_smiles | target_key | reason_names | score_num / score_den |
|---|---|---|---|---|
| C01 | `Oc1ccccc1` | `c1ccccc1` | IDENTITY+SIMILARITY | 3 / 3 |
| C02 | `CCc1ccccc1` | `c1ccccc1` | IDENTITY+SIMILARITY | 3 / 3 |
| C03 | `c1ccncc1` | `c1ccncc1` | ONE_EDIT | 3 / 9 |

Phenol and ethylbenzene share toluene's scaffold (benzene). Pyridine's fingerprint
similarity to benzene is only 1/3, so it is adopted by the edit rule alone. Cyclohexane
does not match.

Every command prints exactly one JSON object on stdout, for example:

```json
{"ok": true, "command": "export", "level": "groups", "groups": 1, "compound_rows": 3,
 "group_counts": [{"group_id": "G0001", "scaffold_count": 2, "compound_count": 3}], ...}
```

## Usage

### Inputs

| What | Format | Columns |
|---|---|---|
| Reference compounds (`--seeds`) | TSV with header, or Parquet | `seed_id` (non-empty, unique), `smiles` |
| External compounds | TSV with header (optionally `.gz`), or Parquet, listed in `catalog.json` | `source_id`, `vendor_id` (may repeat), `smiles` |

TSV means UTF-8, tab-separated, one record per line, no quoting. Double quotes are
literal characters. Use Parquet to export fields containing tabs or line breaks.
The external files are listed in `catalog.json`. Paths are relative to it, file order
defines `row_id`, a per-file `source_id` replaces the column, and `columns` maps other column names.

```json
{"files": [{"path": "vendorA.tsv.gz", "source_id": "vendorA"}, {"path": "vendorB.parquet"}],
 "columns": {"vendor_id": "catalog_number", "smiles": "SMILES"}}
```

`scaf init --out DIR` writes templates of `chem.yml`, `run.yml` and `catalog.json`.

### Workflows

| Situation | Commands |
|---|---|
| The same external catalog will be searched repeatedly | `cluster` → `build` (once) → `search` (per reference set) → `export` |
| External files are searched once | `cluster` → `scan` → `export` |

`search` and `scan` produce the same kind of run directory with the same results.

### Commands

| Command | Purpose |
|---|---|
| `scaf doctor` | Check the installation: versions, CPU kernel, GPUs and their use, built-in example |
| `scaf cluster` | Reference compounds → scaffold groups (`queries/`) |
| `scaf build` | External catalog → persistent scaffold index (`index/`) |
| `scaf search` | Search an index with a queries directory (`run/`); `--engine cpu \| gpu \| auto \| reference` |
| `scaf scan` | Search raw external files once, without an index (`run/`) |
| `scaf export` | `--level groups` (counts), `scaffolds` (hit scaffolds) or `compounds` (every matching row), as Parquet or TSV |
| `scaf verify` | Consistency checks on any directory scaf created (`--deep` also re-hashes files) |
| `scaf inspect` | What a directory contains and how far an interrupted run got, without reading the data |
| `scaf init` | Template configuration files |
| `scaf describe` | Machine-readable reference of every command, option, config key, table and error code |

Global options go before the command: `scaf --quiet search ...` (no progress on stderr),
`scaf --pretty ...` (indented JSON). Run `scaf describe` for every option.

### Configuration

| Setting | Where | Default |
|---|---|---|
| Cluster threshold | `chem.yml`: `cluster_threshold` | `"0.65"` |
| Search threshold | `run.yml`: `search_threshold`, or `--threshold 0.75` | `"0.75"` |
| Edit rules | `run.yml`: `edit_rules`, or `--edit-rules AROM_CH_N_1` / `none` | none |

Thresholds are exact decimals: in YAML they **must be quoted** (`search_threshold: "0.75"`);
an unquoted float is rejected. All comparisons are done in integer arithmetic.

### Results

`run/group_hits.parquet` has one row per (group, external scaffold):

| Column | Meaning |
|---|---|
| `group_id` | `G0001`, … (valid for that `queries/` directory only) |
| `kind`, `target_key` | `RING` + canonical Murcko scaffold, or `ACYCLIC` + canonical parent molecule |
| `score_num` / `score_den` | Tanimoto with the best reference of the group, as unreduced integers |
| `best_reference_key` | The reference scaffold giving that maximum (ties: smallest key) |
| `reasons` / `reason_names` | Bit set: `IDENTITY`=1, `SIMILARITY`=2, `ONE_EDIT`=4 |
| `member_count` | External input rows carrying this scaffold |

- The score is the maximum over **all** references of the group, not only its center, and
  is reported even when it is below the threshold (a hit adopted only by an edit rule).
- An external row can appear in several groups. Counts are external input rows: duplicate
  vendor ids or SMILES stay separate rows.
- `export --level compounds` writes one file per group (`G0001.parquet`, split into
  `G0001.part-NNNNN.parquet` above `--part-rows`) with the columns `group_id, row_id,
  source_id, vendor_id, original_smiles, kind, target_key, reasons, reason_names,
  score_num, score_den, best_reference_key`.
- Get counts before a full export: `export --level groups` reads no SMILES. There is no
  implicit row limit anywhere.
- Map `best_reference_key` back to your seeds with `queries/query_members.parquet`
  (`reference_key` → `seed_id`). `run/edit_evidence.parquet` lists which reference each edit
  started from.
- Rows that could not be searched are in `rejected/` with `error` one of `EMPTY`,
  `PARSE_ERROR`, `SANITIZE_ERROR`, `OUT_OF_SCOPE` (no carbon-containing component),
  `COMPUTE_ERROR`.

### Search engines and GPUs

| Engine | Description |
|---|---|
| `cpu` (default) | Native AND + popcount kernel on `--workers` processes |
| `gpu` | CuPy / CUDA, one process per device |
| `auto` | Estimates both and takes the faster; uses `cpu` when no idle GPU exists |
| `reference` | Slow all-pairs oracle, for checking small data |

All engines write byte-identical tables, and the result names the engine used. `scan` runs
on the CPU.

- `--gpu-devices auto` (default) takes `--gpu-count` (default 1) **idle** devices: no
  compute process, at most 1 GiB of memory in use, not computing. If none is idle,
  `--engine gpu` fails with `GPU_UNAVAILABLE` and `--engine auto` uses the CPU. Inside a
  container other containers' processes are invisible to NVML, so only memory and
  utilization are judged there.
- `--gpu-devices 0,1` names devices explicitly and is taken as given. Numbers are positions
  among the devices visible to the process (`CUDA_VISIBLE_DEVICES`, or Docker's
  `--gpus '"device=6,7"'`).

```sh
docker run --rm --gpus '"device=0,1"' --user "$(id -u):$(id -g)" -v "$PWD":/data \
  chemotype:gpu search --queries queries --index index --engine gpu --gpu-count 2 --out run
```

Whether the GPU pays off depends on the machine: on a host with many AVX-512 cores the CPU
engine is as fast as one or two GPUs (see [Performance](#performance)). `--engine auto`
decides from estimates.

### Automation contract

- **stdout** is exactly one JSON object on one line; check `ok`. On failure read
  `error.code`, `error.message`, `error.hint` (and `error.details`).
- **stderr** is progress as JSON Lines; never parse it for results.
- **Exit status** is `0` on success and fixed per error code otherwise.
- **Nothing is interactive.** Existing output is never overwritten without `--force`, and
  `--force` deletes a directory only if scaf made it and it holds nothing else.
- **Resuming a run.** Check `scaf inspect DIR` after an interruption. If unpublished,
  rerun `build`, `search` or `scan` with the same arguments to reuse completed tasks.
  The output is usable once `manifest.json` is published, even if cleanup was interrupted.
  Run `scaf verify DIR --deep` to check the files.
- **Upgrading to format v3.** Index and run scaffold keys now use 64-bit Arrow offsets.
  Recreate older queries, indexes and runs from the original inputs in new directories,
  or use `--force` to replace them. The format number contributes to the chemistry digest,
  so rebuilding the same inputs changes the query and index digests and the `run_id`.
  Finish any interrupted v2 work with the old version if you need its results.
  Existing TSV and Parquet exports remain usable.
- **Inputs are snapshots**: a file that changes while it is read stops the command with
  `CHECKSUM_CHANGED` before anything is published.
- **Deterministic**: same inputs and settings give byte-identical tables.

The full contract for programs and AI agents is in [AGENTS.md](AGENTS.md); the same
information is available as data from `scaf describe`.

<details>
<summary>Error codes</summary>

| Code | Exit | Typical cause → what to do |
|---|---|---|
| `USAGE` | 2 | Bad arguments → `scaf describe` |
| `INPUT_INVALID` | 3 | Missing column, empty or duplicate `seed_id`, empty or corrupt file → fix the input; `error.details` names it |
| `CONFIG_INVALID` | 4 | Unknown key, unquoted threshold, unknown edit rule |
| `CONFIG_MISMATCH` | 5 | Queries and index built with different chemistry settings or RDKit → rebuild one of them |
| `CHECKSUM_CHANGED` | 6 | An input file changed while being read or since an interrupted run → restore it and rerun (resumes), or `--force` |
| `INDEX_CORRUPT` | 7 | Directory unpublished, damaged, or written by another scaf format version → rerun the creating command; `scaf verify --deep` |
| `NO_VALID_REFERENCES` | 8 | No seed produced a scaffold → check the `smiles` column |
| `OUTPUT_EXISTS` | 9 | `--out` is occupied → new path, or `--force` |
| `NOT_FOUND` | 10 | Path or group id does not exist |
| `GPU_UNAVAILABLE` | 11 | No CuPy, no visible device, or every device busy → `--engine cpu` or `auto` |
| `VERIFY_FAILED` | 12 | A consistency check failed; `error.details.checks` lists them |
| `IO_ERROR` | 13 | Disk full, permission denied, path is a file → fix the cause and rerun (resumes) |
| `SELFTEST_FAILED` | 14 | `scaf doctor`'s example gave a wrong result |
| `CHEMISTRY_BROKEN` | 15 | RDKit on this machine fails the built-in chemistry check; nothing was processed → use the Docker image or another RDKit build |
| `INTERNAL` | 70 | Bug; traceback on stderr |
| `INTERRUPTED` | 130 | Ctrl-C or SIGTERM → rerun (resumes) |

</details>

## How it works

1. **Normalize** each SMILES with RDKit on a search-only copy: drop atom maps, isotopes and
   stereo, keep charges, take the largest carbon-containing fragment. The original SMILES
   is kept for output.
2. **Key**: the canonical Murcko scaffold (`RING`), or the whole parent molecule when it
   has no ring (`ACYCLIC`). The two kinds are never compared with each other.
3. **Fingerprint** each scaffold with binary Morgan (radius 2, 2048 bits). During
   `build`, scaf computes one fingerprint per unique catalog key after deduplication.
4. **Cluster** the reference scaffolds with a deterministic Butina variant (threshold
   0.65): the scaffold with the most unassigned neighbours becomes a center, ties go to
   the smallest key.
5. **Adopt** an external scaffold into a group when it is identical to a reference of the
   group, when its maximum Tanimoto over the group's references reaches the search
   threshold (0.75), or when an enabled edit rule produces it from one of them. All
   decisions use exact integer arithmetic on bit counts.

`build` deduplicates the catalog into unique scaffolds across 256 shards, so a search
compares references with unique scaffolds rather than rows and prunes candidates by
ON-bit count. `scan` instead keeps the references in an inverted index over fingerprint
bits and reads the external files once. Both produce the same run directory.

## What the matching means (and does not)

- Stereo, isotopes and atom maps are ignored; formal charges are kept. There is no
  tautomer canonicalization or neutralization.
- Matching is on the **Murcko scaffold**: side chains are ignored, but a ring added on a
  side chain changes the scaffold. "All compounds containing core X" is a substructure
  question this tool does not answer.
- `AROM_CH_N_1` accepts exactly one aromatic CH ↔ N swap in a six-membered aromatic ring
  (benzene ↔ pyridine). Not `[nH]`, not two swaps.
- The thresholds 0.65 / 0.75 are starting values. They have not been calibrated against
  known chemical series (precision / recall); do that on your own data.

## Performance

These measurements predate the format v3 changes to `build`. The Docker images ran on
one host with two Intel Xeon Gold 6530 CPUs (64 cores / 128 threads, AVX-512) and
NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs. The benchmarks used generated
molecules (see [`benchmarks/`](benchmarks)) and default settings (thresholds 0.65 / 0.75,
no edit rules). Results can vary with the hardware and software version.

**Searching 60 million scaffolds** — 60,000,000 synthetic scaffolds and 1,068 reference
scaffolds gave 62.8 billion same-kind pairs and 261,769 group–scaffold hits. After one
warm-up per engine, p50 and p95 cover 30 complete CLI runs including startup and output.

| Engine | CLI p50 | CLI p95 | Effective scoring rate |
|---|---|---|---|
| `cpu`, 128 workers | 3.13 s | 3.21 s | 29 billion pairs/s |
| `gpu`, 1 device | 5.41 s | 5.80 s | 15 billion pairs/s |
| `gpu`, 2 devices | 4.37 s | 4.63 s | 20 billion pairs/s |

The effective scoring rate is `pairs_per_s = pairs_possible / score_s`. The numerator
counts all same-kind pairs before pruning. The denominator measures the shard tasks,
including worker startup and writing intermediate files. The final merge and publication
are timed separately. The search JSON also reports `pairs_within_bounds`, the number of
pairs that pass the ON-bit count bounds.

All runs wrote byte-identical tables. On this host the CPU engine was the fastest.
The balance depends on the number of cores and their instruction set, and `--engine auto`
estimates both for each job.

**A 100-million-row catalog, end to end** — 16 TSV files, 100,000,000 rows (4.0 million
of them rejected; the generator includes invalid rows on purpose), 5,000 seeds →
2,370 reference scaffolds in 1,732 groups:

| Step | Time | Rate | Notes |
|---|---|---|---|
| `build` | 515 s | 200,000 rows/s | 322,000 unique scaffolds; index 1.6 GB; peak temporary disk 3.2 GB; peak memory 171 MB (main), 428 MB (largest worker) |
| `search`, cpu / gpu | 1.1 s / 2.5 s | | 21,302 group–scaffold hits, 63.1 million group–compound rows; byte-identical |
| `scan` | 517 s | 199,000 rows/s | same tables as `search` |
| `export --level compounds` | 70 s | 900,000 rows/s | 63.1 million rows, 500 MB of Parquet in 1,732 files |
| `verify --deep` (index) | 9 s | | all checks pass |

In these runs, RDKit determined the throughput of `build` and `scan` (about 1,600 rows/s
per worker process). `search` benefits from comparing only unique scaffolds.

**Single-thread comparison with FPSim2** — the 321,977 ring scaffolds of that index ×
2,348 ring reference scaffolds at threshold 0.75. All three runs returned 22,697 hits.

The timers cover different work. Each scaf timer covers one kernel call with precomputed
fingerprints, sorted targets and ON-bit counts ready. The FPSim2 timer covers one
`similarity` call per query, including SMILES parsing and Morgan fingerprint generation
for each query. Database creation and engine initialization happen before that timer.
Each rate divides all possible ring pairs by the corresponding time.

| Implementation | Time | Pairs/s |
|---|---|---|
| scaf native kernel (AVX-512) | 2.6 s | 287 million |
| FPSim2 0.7.5 (SMILES queries) | 14.5 s | 52 million |
| scaf NumPy fallback | 40.6 s | 19 million |

<details>
<summary>Running these benchmarks</summary>

Run from the repository root inside the GPU test image (`chemotype:gpu-test`), which
contains `benchmarks/` and the molecule generator in `tests/`:

```sh
python benchmarks/make_catalog.py --rows 100000000 --seeds 5000 --files 16 --out cat100m
scaf cluster --seeds cat100m/seeds.tsv --out q5000
scaf build   --catalog cat100m/catalog.json --out idx100m
scaf search  --queries q5000 --index idx100m --engine cpu --out run_cpu   # and --engine gpu
scaf scan    --queries q5000 --catalog cat100m/catalog.json --out run_scan
scaf export  --run run_cpu --level compounds --out hits
scaf verify  --deep idx100m

head -n 2001 cat100m/seeds.tsv > seeds2000.tsv            # 2,000 seeds → 1,068 scaffolds
scaf cluster --seeds seeds2000.tsv --out q2000
python benchmarks/make_synthetic_index.py --base-index idx100m --scaffolds 60000000 --out idx60m
python benchmarks/bench.py --repeats 30 --warmup 1 -- \
  search --queries q2000 --index idx60m --engine cpu --out run60       # gpu: --engine gpu --gpu-devices 0 (or 0,1)

pip install fpsim2
python benchmarks/compare_fpsim2.py --index idx100m --queries q5000 --threshold 0.75 --out fpsim2
```

The synthetic index takes the fingerprints of real scaffolds and flips a few bits, so it
can be searched and verified but has no compounds to export. It needs about 18 GB of disk.

</details>

## Development

```sh
docker build -t chemotype:test --target test .
docker run --rm chemotype:test                                   # full test suite

# against the working tree, without rebuilding
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/work/src \
  -v "$PWD":/work -w /work chemotype:test python -m pytest -p no:cacheprovider

# GPU tests (needs a CUDA device)
docker build -t chemotype:gpu-test --build-arg VARIANT=gpu --target test .
docker run --rm --gpus '"device=0"' chemotype:gpu-test
```

The suite covers the worked example; agreement of `search` (cpu, gpu, reference) and `scan`
(inverted, block, auto) on groups, reasons, scores, tie-breaks and exported rows; the
native kernel against the NumPy kernel for every instruction-set variant; threshold
boundaries; interrupt and resume (fault injection, SIGTERM, a full disk) giving output
byte-identical to an uninterrupted run; `--force` and export rollback safety; input edge
cases. With a GPU visible, the device kernel is checked pair for pair against the CPU
kernel, including recovery from a real out-of-memory error and runs on two devices.

| Path | Contents |
|---|---|
| `src/chemotype/` | The package: CLI (`cli.py`), chemistry (`chem.py`), clustering, index build, search, scan, export, verify |
| `src/chemotype/_ckernel.c` | Native CPU kernel (optional C extension) |
| `tests/` | pytest suite; `molgen.py` generates test molecules |
| `benchmarks/` | Catalog and index generators, timing harness, FPSim2 comparison |
| `examples/` | The quick-start data set |
| `AGENTS.md` | Operating contract for programs and AI agents |

## Contributing

Issues and pull requests are welcome. Please run the test suite (above) before opening a
pull request, and include a test for any change in behaviour. Changes to the on-disk
layout must bump `FORMAT_VERSION` in `src/chemotype/__init__.py`.

## License

[Apache License 2.0](LICENSE)
