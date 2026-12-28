"""`scaf describe`: everything a caller needs to drive the CLI, as data."""

from __future__ import annotations

from . import FORMAT_VERSION, __version__, chem, edits
from .config import DEFAULT_CLUSTER_THRESHOLD, DEFAULT_SEARCH_THRESHOLD
from .errors import ERROR_CODES
from .reference import REASON_NAMES

TABLES = {
    "queries/query_members.parquet": {
        "row": "one valid reference compound",
        "order": ["group_id", "kind", "reference_key", "seed_id"],
        "columns": {
            "group_id": "string, e.g. G0001. Valid for this queries directory only.",
            "center_kind": "string, kind of the group's center scaffold",
            "center_key": "string, canonical key of the group's center scaffold",
            "kind": "string, RING or ACYCLIC",
            "reference_key": "string, canonical scaffold key of this seed",
            "seed_id": "string",
            "original_smiles": "string, exactly as given",
            "input_row": "uint64, 1-based data row in the seed file",
        },
    },
    "queries/query_scaffolds.parquet": {
        "row": "one unique reference scaffold",
        "order": ["kind", "reference_key"],
        "columns": {
            "ref_id": "uint32, position in (kind, reference_key) order",
            "kind": "string", "reference_key": "string", "group_id": "string",
            "group_index": "uint32, 0-based group number",
            "is_center": "bool", "on_bits": "uint16",
            "fingerprint": "fixed_size_binary[256], bit i = byte[i//8] >> (i%8) & 1",
        },
    },
    "queries/rejected.parquet": {
        "row": "one unusable seed",
        "columns": {"input_row": "uint64", "seed_id": "string", "original_smiles": "string",
                    "error": "string, one of reject_reasons"},
    },
    "queries/query_edits.parquet": {
        "row": "one scaffold key reachable from a ring reference by one edit (all rules, enumerated at cluster time)",
        "columns": {"group_index": "uint32", "rule": "string", "source_ref": "uint32, ref_id of the source",
                    "edited_key": "string, kind RING"},
    },
    "index/catalog_rows/chunk-NNNNNN.parquet": {
        "row": "one external input row (valid or not)",
        "order": ["row_id"],
        "columns": {
            "row_id": "uint64, 0-based, assigned in catalog.json file order then row order",
            "source_id": "string", "vendor_id": "string, may repeat",
            "original_smiles": "string, exactly as given",
            "chunk_id": "uint32, input chunk this row was read in (see manifest.chunks)",
            "input_file": "uint16, index into manifest.inputs",
            "input_row": "uint64, 1-based data row within that file",
        },
    },
    "index/rejected/chunk-NNNNNN.parquet | run/rejected/chunk-NNNNNN.parquet": {
        "row": "one external row that was not searched",
        "columns": {"row_id": "uint64", "source_id": "string", "vendor_id": "string",
                    "original_smiles": "string", "input_file": "uint16", "input_row": "uint64",
                    "error": "string, one of reject_reasons"},
    },
    "index/shards/XX/": {
        "row": "binary scaffold index of one of 256 shards (XX = first byte of SHA-256 of the "
               "length-prefixed kind and key, in hex)",
        "files": {
            "dict.arrow": "Arrow IPC file (memory-mappable): kind, key (large_string), local_id (uint32), member_count "
                          "(uint64), on_bits (uint16); sorted by (kind, key); local_id is the row position",
            "fp.bin": "256 bytes per scaffold, sorted by (kind, on_bits, key)",
            "fp_lid.bin": "uint32 little-endian local_id of each fp.bin row",
            "popstart.bin": "uint64[2][2050]: for kind ACYCLIC then RING, first fp.bin row of each "
                            "ON-bit count 0..2048, then the end row",
            "members.bin": "row_id of every member compound, grouped by local_id, ascending; "
                           "uint32 or uint64 per manifest.row_id_dtype",
            "offsets.bin": "uint64[n+1]; members of local_id i are members[offsets[i]:offsets[i+1]]",
        },
    },
    "run/group_hits.parquet": {
        "row": "one (group, external scaffold) adoption; unique on (run_id, group_id, kind, target_key)",
        "order": ["group_id", "kind", "target_key"],
        "columns": {
            "run_id": "string", "group_id": "string", "kind": "string",
            "target_key": "large_string, canonical key of the external scaffold",
            "score_num": "uint32, common ON bits with the best reference (unreduced numerator)",
            "score_den": "uint32, union ON bits (unreduced denominator)",
            "score": "float64, score_num/score_den for display only",
            "best_reference_key": "large_string, reference of the group with the maximum score; ties -> smallest key",
            "reasons": "uint8 bit set, see reasons",
            "reason_names": "string, e.g. IDENTITY+SIMILARITY",
            "member_count": "uint64, external input rows carrying this scaffold",
            "shard_id": "int16, index runs only", "local_id": "uint32, index runs only",
        },
    },
    "run/edit_evidence.parquet": {
        "row": "one edit that produced a hit; unique on (target, group, rule, source_key)",
        "columns": {"run_id": "string", "group_id": "string", "kind": "string", "target_key": "large_string",
                    "rule": "string", "source_key": "large_string, reference scaffold the edit started from"},
    },
    "run/group_counts.parquet": {
        "row": "one group (all groups, including those without hits)",
        "columns": {"run_id": "string", "group_id": "string", "scaffold_count": "uint64",
                    "compound_count": "uint64, external input rows; a row can count in several groups"},
    },
    "run/hit_index.arrow": {
        "row": "scan runs only: the row range of a scaffold inside one hit_rows chunk file "
               "(lets export read exactly the rows it needs)",
        "order": ["kind_code", "target_key", "chunk_id"],
        "columns": {"kind_code": "uint8, 0 = ACYCLIC, 1 = RING", "target_key": "large_string",
                    "chunk_id": "uint32", "row_start": "uint64, first row of the scaffold in that file",
                    "row_count": "uint64"},
    },
    "run/hit_rows/chunk-NNNNNN.parquet": {
        "row": "scan runs only: one external row whose scaffold was adopted by at least one group",
        "order": ["kind", "target_key", "row_id"],
        "columns": {"row_id": "uint64", "source_id": "string", "vendor_id": "string",
                    "original_smiles": "string", "kind": "string", "target_key": "large_string"},
    },
    "export --level compounds": {
        "row": "one (group, external input row)",
        "order": ["group_id", "kind", "target_key", "row_id"],
        "columns": {"group_id": "string", "row_id": "uint64", "source_id": "string", "vendor_id": "string",
                    "original_smiles": "string", "kind": "string", "target_key": "large_string",
                    "reasons": "uint8", "reason_names": "string", "score_num": "uint32",
                    "score_den": "uint32", "best_reference_key": "large_string"},
    },
}

ENGINES = {
    "cpu": "default. Native AND+popcount kernel (AVX-512 VPOPCNTDQ, AVX2, POPCNT or generic, chosen at run "
           "time; NumPy fallback when the native kernel is not built) on --workers processes.",
    "gpu": "CuPy/CUDA. One process per device. --gpu-devices auto takes --gpu-count idle devices and never "
           "one another process is using; an explicit list such as 0,1 is taken as given. Fails with "
           "GPU_UNAVAILABLE when no device can be used.",
    "auto": "estimates the finishing time of cpu and gpu for this job and takes the faster one; uses cpu "
            "when no idle GPU exists. The result reports engine and engine_reason.",
    "reference": "all-pairs oracle in plain Python integers, for checking small data.",
    "guarantee": "every engine writes byte-identical group_hits, edit_evidence and group_counts tables; a "
                 "search interrupted on one engine can be resumed on another.",
}

ENVIRONMENT = {
    "SCAF_KERNEL": "auto (default) | native | numpy - which CPU kernel to use",
    "CUDA_VISIBLE_DEVICES": "restricts and orders the GPUs scaf may use; device numbers in scaf are positions "
                            "in that list. Inside Docker use --gpus '\"device=...\"' instead.",
}

MEASUREMENTS = {
    "every command": "elapsed_s; peak_rss_mb {main, largest_worker}",
    "build": "timings {plan_s, normalize_s, index_s, publish_s}; rows_per_s; temp_disk_high_water_bytes",
    "search": "timings {score_s, write_s}; pairs_possible; pairs_within_bounds; pairs_per_s; workers; "
              "gpu_devices; gpu_memory_pool_mb; gpu_blocks_on_cpu. CPU/GPU pairs_per_s uses all same-kind "
              "pairs before pruning divided by score_s (shard processing). pairs_within_bounds counts "
              "pairs passing the ON-bit bounds. pairs_per_s is null when tasks are reused.",
    "scan": "timings {plan_s, scan_s, write_s}; rows_per_s; rows_per_s_per_worker; cache_hit_rate; pairs_scored",
    "export": "write_s (from fixed counts to the last byte); rows_per_s; bytes_written; bytes_per_s",
}

WORKFLOWS = {
    "first use on a machine": ["scaf doctor"],
    "repeated searches of the same catalog": [
        "scaf cluster --seeds seeds.tsv --out queries/",
        "scaf build --catalog catalog.json --out index/",
        "scaf search --queries queries/ --index index/ --out run/",
        "scaf export --run run/ --level groups --out counts/",
        "scaf export --run run/ --level compounds --out hits/",
    ],
    "one-off search of raw files": [
        "scaf cluster --seeds seeds.tsv --out queries/",
        "scaf scan --queries queries/ --catalog catalog.json --out run/",
        "scaf export --run run/ --level compounds --group G0001 --out hits/",
    ],
    "check an artifact": ["scaf inspect run/", "scaf verify run/"],
}


def describe(commands: list[dict]) -> dict:
    return {
        "name": "scaf",
        "version": __version__,
        "format_version": FORMAT_VERSION,
        "rdkit_version": chem.rdkit_version(),
        "contract": {
            "stdout": "exactly one JSON object on one line; check the boolean field 'ok'",
            "stderr": "progress as JSON Lines (use --quiet to silence); never contains results",
            "exit_status": "0 on success, otherwise the status of the error code",
            "interaction": "none; nothing is overwritten without --force",
            "force": "--force requires a scaf manifest or state and the creating command's exact layout. "
                     "After publication, work files are accepted only during interrupted cleanup when "
                     "the state and task checksums confirm ownership. Foreign entries cause OUTPUT_EXISTS "
                     "with the paths in error.details.foreign_entries.",
            "export_replacement": "an export is written completely into .scaf-export-staging, then swapped in "
                                  "with a journal (.scaf-export-switch.json); a failure or interruption at any "
                                  "point leaves the previous export, or is rolled back to it by the next "
                                  "export into the same directory",
            "inputs_are_snapshots": "every chunk is checked against a SHA-256 taken when the run was planned "
                                    "(bytes of a TSV chunk, values of a Parquet chunk) before anything is "
                                    "written for it; a file that changes during planning or mid-run ends in "
                                    "CHECKSUM_CHANGED, and after restoring it the same command resumes from "
                                    "verified chunks only",
            "format_version": "recreate older queries, indexes and runs from their inputs in new directories "
                              "or with --force. Other formats fail with INDEX_CORRUPT for published artifacts "
                              "and OUTPUT_EXISTS for interrupted runs.",
            "tsv": "UTF-8 with literal double quotes. Fields containing tab, CR or LF require Parquet export.",
            "identity": "index_digest and run_id cover file contents plus the catalog definition (column "
                        "mapping, per-file constants) and the chemistry settings. The chemistry digest "
                        "includes the format version, so a format upgrade changes these identifiers.",
            "resume": "until manifest.json is published, rerun build/search/scan with identical inputs and "
                      "settings to reuse finished tasks. After publication, use inspect and verify even if "
                      "cleanup was interrupted.",
            "determinism": "identical inputs and settings give byte-identical tables; search, scan and "
                           "the reference engine give the same groups, reasons and maximum scores",
            "global_options": {"--quiet": "no progress on stderr", "--pretty": "indent the JSON result",
                               "placement": "before the command name: scaf --quiet search ..."},
        },
        "commands": commands,
        "inputs": {
            "seeds": {"format": "TSV with header (UTF-8, tab separated, no quoting) or Parquet",
                      "columns": {"seed_id": "non-empty, unique", "smiles": "string"}},
            "external": {"format": "TSV with header, optionally gzip, or Parquet; listed in catalog.json",
                         "columns": {"source_id": "string (or a per-file constant in catalog.json)",
                                     "vendor_id": "string, duplicates allowed", "smiles": "string"}},
        },
        "configs": {
            "chem.yml": {
                "profile": {"default": chem.PROFILE, "note": "only this profile exists"},
                "cluster_threshold": {"default": DEFAULT_CLUSTER_THRESHOLD,
                                      "note": "quoted decimal string in (0, 1], at most 6 fractional digits"},
                "fingerprint": {"default": chem.DEFAULT_FINGERPRINT,
                                "note": "fp_size is fixed at 2048; count_simulation must be false"},
                "rdkit_version": {"default": None, "note": "optional pin; mismatch fails with CONFIG_MISMATCH"},
            },
            "run.yml": {
                "search_threshold": {"default": DEFAULT_SEARCH_THRESHOLD,
                                     "note": "quoted decimal string; unquoted floats are rejected"},
                "edit_rules": {"default": [], "available": list(edits.RULES)},
            },
            "catalog.json": {
                "files": "list of {path (relative to catalog.json), format: tsv|parquet, "
                         "compression: none|gzip, source_id: optional constant}; order defines row_id",
                "columns": "optional {source_id, vendor_id, smiles} -> column names in the files",
            },
        },
        "engines": ENGINES,
        "environment": ENVIRONMENT,
        "measurements_in_results": MEASUREMENTS,
        "kinds": {"RING": "key is the canonical Murcko scaffold (atom and bond types kept)",
                  "ACYCLIC": "no ring: key is the canonical parent molecule; only compared with ACYCLIC"},
        "reasons": {
            "bits": {name: bit for bit, name in REASON_NAMES.items()},
            "IDENTITY": "the group has a reference with the same kind and key",
            "SIMILARITY": "maximum Tanimoto over the group's same-kind references >= search_threshold",
            "ONE_EDIT": "an enabled edit rule turns a ring scaffold of the group into this key",
            "adoption": "any of the three; all that hold are OR-ed into 'reasons'",
        },
        "edit_rules": {
            "AROM_CH_N_1": "swap one aromatic CH <-> aromatic N (no H) in a six-membered aromatic ring; "
                           "atom must have degree 2 and charge 0; [nH] and double swaps excluded",
        },
        "reject_reasons": {
            chem.EMPTY: "missing or blank SMILES",
            chem.PARSE_ERROR: "RDKit could not parse the SMILES",
            chem.SANITIZE_ERROR: "parsed but chemically invalid",
            chem.OUT_OF_SCOPE: "no carbon-containing component",
            chem.COMPUTE_ERROR: "scaffold or fingerprint computation anomaly (e.g. no ON bit)",
        },
        "tables": TABLES,
        "error_codes": {code: {"exit_status": status, "meaning": meaning}
                        for code, (status, meaning) in ERROR_CODES.items()},
        "workflows": WORKFLOWS,
    }
