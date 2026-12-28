# Driving `scaf` as an agent

`scaf` groups reference compounds by scaffold and pulls every external compound whose
scaffold matches a group, with the reason it matched. Everything below is also available
as data from `scaf describe`.

Start on any new machine with **`scaf doctor`**: it reports versions, the CPU kernel, every
visible GPU with its current use, and runs a built-in example end to end (on the GPU too
when one is usable).

## Contract

- **stdout is exactly one JSON object on one line.** Check `ok`. On failure read
  `error.code`, `error.message`, `error.hint`.
- **stderr is progress** (JSON Lines). Never parse it for results. `scaf --quiet <command>`
  silences it. Global options go *before* the command name.
- **Exit status**: `0` success, otherwise fixed per error code (table below).
- **Nothing is interactive.** Existing output is never overwritten unless you pass `--force`.
  `--force` deletes a directory only if it identifies itself as scaf's *and* everything in
  it, at any depth, is what the command that made it writes there; a stray or copied file
  anywhere inside makes it refuse (`OUTPUT_EXISTS`, with the paths in
  `error.details.foreign_entries`). `export --force` swaps the new export in through a
  journal: if it fails or is interrupted at any point, the previous export stays (or is
  restored by the next export into the same directory).
- **Formats do not mix.** Format v3 uses 64-bit Arrow offsets for index and run scaffold
  keys. Recreate older queries, indexes and runs from the inputs in new directories or
  with `--force`. A different format returns `INDEX_CORRUPT` when published and
  `OUTPUT_EXISTS` when interrupted. Use the original version to finish an older run.
  The format number contributes to the chemistry digest, so query and index digests
  and `run_id` change across formats even with identical inputs.
- **Inputs are snapshots.** Do not modify an input file while a command is reading it: the
  command stops with `CHECKSUM_CHANGED` and publishes nothing. Restore the file and rerun the
  same command; it resumes from the chunks that were verified.
- **Interrupted `build` / `search` / `scan`.** Check `scaf inspect DIR`. Before publication,
  rerun the identical command to reuse finished tasks (`"resumed": true`). Once
  `manifest.json` exists, the artifact is usable even if cleanup stopped. Check it with
  `scaf verify DIR --deep`. In that case `--force` accepts leftover work files only when
  the matching state and task checksums establish ownership.
- **Deterministic**: same inputs and settings give byte-identical tables. `search` with any
  engine, `scan`, and `search --engine reference` return the same groups, reasons and scores.

## Inputs

| What | Format | Columns |
|---|---|---|
| reference compounds (`--seeds`) | TSV with header, or Parquet | `seed_id` (non-empty, unique), `smiles` |
| external compounds | TSV with header (optionally `.gz`), or Parquet, listed in `catalog.json` | `source_id`, `vendor_id` (may repeat), `smiles` |

TSV means UTF-8, tab separated, one record per line, **no quoting**.
Double quotes are literal. Export fields containing tabs, CR or LF as Parquet.

```json
{"files": [{"path": "vendorA.tsv.gz", "source_id": "vendorA"}, {"path": "vendorB.parquet"}],
 "columns": {"vendor_id": "catalog_number", "smiles": "SMILES"}}
```

Paths are relative to `catalog.json`. A per-file `source_id` constant replaces the column.
File order defines `row_id`. `scaf init --out DIR` writes template `chem.yml`, `run.yml`,
`catalog.json`.

## Which path

| Situation | Commands |
|---|---|
| The same external catalog will be searched repeatedly | `cluster` → `build` (once) → `search` (per query set) → `export` |
| External files are searched once | `cluster` → `scan` → `export` |

```sh
scaf doctor
scaf cluster --seeds seeds.tsv --out queries/
scaf build   --catalog catalog.json --out index/
scaf search  --queries queries/ --index index/ --threshold 0.75 --out run/
scaf scan    --queries queries/ --catalog catalog.json --threshold 0.75 --out run2/
scaf export  --run run/ --level groups    --out counts/     # cheap: counts only
scaf export  --run run/ --level compounds --out hits/       # one file per group
scaf export  --run run/ --level compounds --group G0001 --format tsv --out g1/
scaf verify  run/
```

Settings: `--config run.yml`, or the overrides `--threshold 0.75` and
`--edit-rules AROM_CH_N_1` (or `none`). In YAML the threshold **must be quoted**
(`search_threshold: "0.75"`); an unquoted float is rejected so the value stays exact.
Defaults: cluster threshold `"0.65"`, search threshold `"0.75"`, no edit rules.

Always get counts before a full export: `export --level groups` returns
`group_counts` in the JSON and reads no SMILES. There is no implicit row limit anywhere.

## Engines (`scaf search --engine`)

| Engine | Use |
|---|---|
| `cpu` (default) | native AND+popcount kernel on `--workers` processes |
| `gpu` | CuPy/CUDA, one process per device |
| `auto` | estimates both and takes the faster; uses `cpu` when no idle GPU exists |
| `reference` | slow all-pairs oracle, small data only |

All engines write byte-identical tables; the result names the engine used (`engine`,
`engine_reason`, `gpu_devices`).

GPU selection: `--gpu-devices auto` (default) takes `--gpu-count` (default 1) **idle**
devices; if none is idle the command fails with `GPU_UNAVAILABLE` (with `auto` engine it
uses the CPU instead). A device is idle when no compute process runs on it, its memory use
is at most 1 GiB and it is not computing. Inside a container NVML cannot see other
containers' processes, so there only memory and utilization are judged; a foreign job that
holds under about 400 MiB and is not computing at that moment is not detected. A device the
same process already used is judged the same way after subtracting that process's own
memory. `--gpu-devices 0,1` names
devices explicitly and is taken as given. Device numbers are positions among the devices
visible to the process (`CUDA_VISIBLE_DEVICES`, or Docker's `--gpus '"device=6,7"'`).
`scaf doctor` lists them with their current memory use.

Whether the GPU pays off depends on the machine: on a host with many AVX-512 cores the CPU
engine can be as fast as one or two GPUs. `--engine auto` decides from estimates.

## Reading results

`run/group_hits.parquet` has one row per (group, external scaffold):

| Column | Meaning |
|---|---|
| `group_id` | `G0001`, ... valid for that `queries/` directory only |
| `kind`, `target_key` | `RING` + canonical Murcko scaffold, or `ACYCLIC` + canonical parent |
| `score_num` / `score_den` | Tanimoto of the best reference in the group, **unreduced** integers |
| `best_reference_key` | the reference scaffold that gives the maximum (ties: smallest key) |
| `reasons` / `reason_names` | bit set: `IDENTITY`=1, `SIMILARITY`=2, `ONE_EDIT`=4 |
| `member_count` | external input rows carrying this scaffold |

A scaffold is adopted when any reason holds. The score is the maximum over **all**
references of the group, not just its center, and is reported even when it is below the
threshold (a hit adopted only by an edit rule). An external row can appear in several
groups. Map `best_reference_key` back to seeds with `queries/query_members.parquet`
(`reference_key` → `seed_id`). `run/edit_evidence.parquet` lists which reference each
edit started from.

Compound export columns: `group_id, row_id, source_id, vendor_id, original_smiles, kind,
target_key, reasons, reason_names, score_num, score_den, best_reference_key`, ordered by
`group_id, kind, target_key, row_id`. Counts are **external input rows**: duplicate
vendor ids or SMILES stay separate rows. Large groups are split into
`<group_id>.part-NNNNN.parquet` files of `--part-rows` rows.

Rows that were not searched are in `rejected/` with `error` one of `EMPTY`, `PARSE_ERROR`,
`SANITIZE_ERROR`, `OUT_OF_SCOPE` (no carbon-containing component), `COMPUTE_ERROR`.

Every successful result also carries measurements: `elapsed_s`, `peak_rss_mb`, `timings`,
and throughput (`rows_per_s`, `pairs_per_s`, `bytes_per_s`) where it applies.
For CPU/GPU search, `pairs_per_s` divides all same-kind pairs before pruning by
`timings.score_s`, the time spent on shard tasks. `pairs_within_bounds` counts pairs
passing the ON-bit count bounds.

## What the matching means (and does not)

- Stereo, isotopes and atom maps are ignored; charges are kept; no tautomer or
  neutralization handling; the largest carbon-containing fragment is used.
- Matching is on the **Murcko scaffold**, so side chains are ignored but a ring added on a
  side chain changes the scaffold. "All compounds containing core X" is a substructure
  question this tool does not answer.
- `AROM_CH_N_1` accepts exactly one aromatic CH↔N swap in a six-membered aromatic ring
  (benzene↔pyridine: Tanimoto is only 1/3, so it needs the rule). Not `[nH]`, not two swaps.
- Thresholds 0.65 / 0.75 are starting values to calibrate on real data, not validated ones.

## Errors

| Code | Exit | Typical cause → what to do |
|---|---|---|
| `USAGE` | 2 | bad arguments → `scaf describe` |
| `INPUT_INVALID` | 3 | missing column, empty/duplicate `seed_id`, empty or corrupt file, wrong directory type → fix input; `error.details` names it |
| `CONFIG_INVALID` | 4 | unknown key, unquoted threshold, unknown edit rule |
| `CONFIG_MISMATCH` | 5 | queries and index built with different chemistry/RDKit → rebuild one of them |
| `CHECKSUM_CHANGED` | 6 | an input file changed while it was read, or since an interrupted run → restore it and rerun (resumes), or `--force` |
| `INDEX_CORRUPT` | 7 | directory unpublished or damaged → rerun the creating command; `scaf verify --deep` |
| `NO_VALID_REFERENCES` | 8 | no seed produced a scaffold → check the `smiles` column |
| `OUTPUT_EXISTS` | 9 | `--out` is occupied → new path, or `--force` |
| `NOT_FOUND` | 10 | path or group id does not exist |
| `GPU_UNAVAILABLE` | 11 | `--engine gpu` without CuPy, without a visible device, or with every device busy → `--engine cpu` or `auto` |
| `VERIFY_FAILED` | 12 | a consistency check failed; `error.details.checks` lists them |
| `IO_ERROR` | 13 | disk full, permission denied, path is a file → fix the cause, rerun (it resumes) |
| `SELFTEST_FAILED` | 14 | `scaf doctor`'s example gave a wrong result; `error.details.selftest.steps` |
| `CHEMISTRY_BROKEN` | 15 | RDKit on this machine fails the built-in chemistry check (known molecule ≠ known scaffold); nothing was processed → use the Docker image or another RDKit build |
| `INTERNAL` | 70 | bug; traceback on stderr |
| `INTERRUPTED` | 130 | Ctrl-C or SIGTERM → rerun (it resumes) |

## Sizing

`--workers N` (default: all CPUs; small jobs automatically use fewer processes).
`--chunk-rows` is the work and resume unit for TSV; by default it is sized from the input
(5000 to 200000 rows) so every worker gets several chunks. A single `.gz` file is
decompressed by one reader and must be re-read from the start on resume; split large
inputs or use plain TSV/Parquet for the best throughput.

Rough guide from one 128-thread host: `build` and `scan` process about 200,000 rows/s
(chemistry-bound); a `search` of 60 million scaffolds against 1,100 references takes a few
seconds; `export` writes about 800,000 rows/s.
