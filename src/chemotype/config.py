"""chem.yml, run.yml and catalog.json: loading, strict validation, digests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import FORMAT_VERSION, chem, edits, fpbits
from .errors import ScafError
from .manifest import digest_obj
from .threshold import Threshold

DEFAULT_CLUSTER_THRESHOLD = "0.65"
DEFAULT_SEARCH_THRESHOLD = "0.75"

CHEM_YML_TEMPLATE = """\
# Chemistry profile. Queries and indexes can only be combined when the digest
# of profile + fingerprint + RDKit version is identical.
profile: scaf-chem-v1
# Tanimoto threshold for grouping the reference scaffolds (quoted decimal string).
cluster_threshold: "0.65"
fingerprint:
  type: morgan
  radius: 2
  fp_size: 2048
  count_simulation: false
  include_chirality: false
  use_bond_types: true
  include_ring_membership: true
# Optional: fail unless exactly this RDKit version is installed.
# rdkit_version: "{rdkit}"
"""

RUN_YML_TEMPLATE = """\
# Search settings. The threshold must be a quoted decimal string so it is exact.
search_threshold: "0.75"
# Optional single-edit rules. Empty by default. Available: AROM_CH_N_1
edit_rules: []
"""

CATALOG_JSON_TEMPLATE = {
    "files": [
        {"path": "external.tsv", "format": "tsv", "compression": "none"},
    ],
    "columns": {"source_id": "source_id", "vendor_id": "vendor_id", "smiles": "smiles"},
}


def _read_yaml(path, what: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        raise ScafError("NOT_FOUND", f"{what} {path} does not exist") from None
    except (OSError, yaml.YAMLError) as exc:
        raise ScafError("CONFIG_INVALID", f"{what} {path} is not readable YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ScafError("CONFIG_INVALID", f"{what} {path} must be a mapping at the top level")
    return data


def _reject_unknown(data: dict, allowed: set[str], what: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ScafError("CONFIG_INVALID", f"{what}: unknown key(s) {unknown}",
                        hint=f"Allowed keys: {sorted(allowed)}. Run `scaf describe` for the schema.")


@dataclass(frozen=True)
class ChemConfig:
    profile: str
    fingerprint: dict
    cluster_threshold: Threshold
    rdkit_version: str  # the version actually in use

    def digest_fields(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "profile": self.profile,
            "fingerprint": self.fingerprint,
            "rdkit_version": self.rdkit_version,
            "kinds": list(chem.KINDS),
        }

    @property
    def digest(self) -> str:
        """Digest of everything that decides keys and fingerprints (not the cluster threshold)."""
        return digest_obj(self.digest_fields())

    def to_json(self) -> dict:
        data = self.digest_fields()
        data["digest"] = self.digest
        return data


def load_chem_config(path=None) -> ChemConfig:
    data = _read_yaml(path, "chem config") if path else {}
    what = f"chem config {path}" if path else "chem config"
    _reject_unknown(data, {"profile", "fingerprint", "cluster_threshold", "rdkit_version", "kinds"}, what)
    profile = data.get("profile", chem.PROFILE)
    if profile != chem.PROFILE:
        raise ScafError("CONFIG_INVALID", f"{what}: profile {profile!r} is not supported",
                        hint=f"The only profile is {chem.PROFILE!r}.")
    if "kinds" in data and sorted(data["kinds"]) != sorted(chem.KINDS):
        raise ScafError("CONFIG_INVALID", f"{what}: kinds must be {list(chem.KINDS)}")
    fp_in = data.get("fingerprint", {}) or {}
    if not isinstance(fp_in, dict):
        raise ScafError("CONFIG_INVALID", f"{what}: fingerprint must be a mapping")
    _reject_unknown(fp_in, set(chem.DEFAULT_FINGERPRINT), f"{what}: fingerprint")
    fp = dict(chem.DEFAULT_FINGERPRINT)
    fp.update(fp_in)
    if fp["type"] != "morgan":
        raise ScafError("CONFIG_INVALID", f"{what}: fingerprint.type must be 'morgan'")
    if fp["fp_size"] != fpbits.FP_BITS:
        raise ScafError("CONFIG_INVALID",
                        f"{what}: fingerprint.fp_size must be {fpbits.FP_BITS} (fixed 256-byte layout)")
    if type(fp["radius"]) is not int or not 0 <= fp["radius"] <= 6:
        raise ScafError("CONFIG_INVALID", f"{what}: fingerprint.radius must be an integer in 0..6")
    for name in ("count_simulation", "include_chirality", "use_bond_types", "include_ring_membership"):
        if type(fp[name]) is not bool:
            raise ScafError("CONFIG_INVALID", f"{what}: fingerprint.{name} must be true or false")
    if fp["count_simulation"]:
        raise ScafError("CONFIG_INVALID", f"{what}: fingerprint.count_simulation must be false "
                                          "(binary fingerprints only)")
    installed = chem.rdkit_version()
    pinned = data.get("rdkit_version")
    if pinned is not None and str(pinned) != installed:
        raise ScafError("CONFIG_MISMATCH",
                        f"{what} pins RDKit {pinned}, but RDKit {installed} is installed",
                        hint="Use the image/environment with the pinned RDKit, or rebuild queries "
                             "and index with the installed one.")
    thr = Threshold.parse(data.get("cluster_threshold", DEFAULT_CLUSTER_THRESHOLD), "cluster_threshold")
    return ChemConfig(profile=profile, fingerprint=fp, cluster_threshold=thr, rdkit_version=installed)


def chem_config_from_manifest(entry: dict, cluster_threshold: str = DEFAULT_CLUSTER_THRESHOLD) -> ChemConfig:
    """Rebuild the chemistry settings recorded in an artifact manifest."""
    return ChemConfig(profile=entry["profile"], fingerprint=dict(entry["fingerprint"]),
                      cluster_threshold=Threshold.parse(cluster_threshold, "cluster_threshold"),
                      rdkit_version=entry["rdkit_version"])


def require_same_chemistry(a: dict, b: dict, name_a: str, name_b: str) -> None:
    """Fail unless two manifest ``chem`` entries describe identical chemistry."""
    if a["digest"] == b["digest"]:
        return
    diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if k != "digest" and a.get(k) != b.get(k)}
    raise ScafError(
        "CONFIG_MISMATCH",
        f"{name_a} and {name_b} were built with different chemistry settings",
        hint="Rebuild one of them so that profile, fingerprint settings and RDKit version agree.",
        details={"differences": diff, name_a: a["digest"], name_b: b["digest"]})


def require_runtime_chemistry(entry: dict, name: str) -> None:
    """Fail unless the installed RDKit is the one an artifact was built with."""
    installed = chem.rdkit_version()
    if entry["rdkit_version"] != installed:
        raise ScafError(
            "CONFIG_MISMATCH",
            f"{name} was built with RDKit {entry['rdkit_version']}, but RDKit {installed} is installed",
            hint="Run with the same RDKit version, or rebuild the artifact.")


@dataclass(frozen=True)
class RunConfig:
    search_threshold: Threshold
    edit_rules: tuple[str, ...]

    def to_json(self) -> dict:
        return {"search_threshold": self.search_threshold.to_json(), "edit_rules": list(self.edit_rules)}

    @property
    def digest(self) -> str:
        return digest_obj({"p": self.search_threshold.p, "q": self.search_threshold.q,
                           "edit_rules": list(self.edit_rules)})


def load_run_config(path=None, threshold: str | None = None, edit_rules: list[str] | None = None) -> RunConfig:
    """run.yml, with optional command-line overrides taking precedence."""
    data = _read_yaml(path, "run config") if path else {}
    what = f"run config {path}" if path else "run config"
    _reject_unknown(data, {"search_threshold", "edit_rules"}, what)
    thr = Threshold.parse(threshold if threshold is not None
                          else data.get("search_threshold", DEFAULT_SEARCH_THRESHOLD), "search_threshold")
    rules = edit_rules if edit_rules is not None else data.get("edit_rules", [])
    if rules is None:
        rules = []
    if not isinstance(rules, list) or not all(isinstance(r, str) for r in rules):
        raise ScafError("CONFIG_INVALID", f"{what}: edit_rules must be a list of rule names")
    unknown = sorted(set(rules) - set(edits.RULES))
    if unknown:
        raise ScafError("CONFIG_INVALID", f"{what}: unknown edit rule(s) {unknown}",
                        hint=f"Available rules: {list(edits.RULES)}.")
    return RunConfig(search_threshold=thr, edit_rules=tuple(sorted(set(rules))))


@dataclass(frozen=True)
class FileSpec:
    path: str            # absolute
    name: str            # as written in the catalog (identifier in manifests)
    format: str          # tsv | parquet
    compression: str     # none | gzip   (tsv only)
    columns: dict        # logical name -> column name in the file
    constants: dict = field(default_factory=dict)  # logical name -> constant value


def _infer_format(name: str) -> tuple[str, str]:
    lower = name.lower()
    compression = "none"
    if lower.endswith(".gz"):
        compression, lower = "gzip", lower[:-3]
    if lower.endswith((".parquet", ".pq")):
        return "parquet", compression
    return "tsv", compression


def make_file_spec(path, name: str | None, columns: dict, fmt: str | None = None,
                   compression: str | None = None, constants: dict | None = None) -> FileSpec:
    name = name or str(path)
    inferred_fmt, inferred_comp = _infer_format(name)
    fmt = fmt or inferred_fmt
    compression = compression or inferred_comp
    if fmt not in ("tsv", "parquet"):
        raise ScafError("CONFIG_INVALID", f"{name}: format must be 'tsv' or 'parquet', got {fmt!r}")
    if compression not in ("none", "gzip"):
        raise ScafError("CONFIG_INVALID", f"{name}: compression must be 'none' or 'gzip', got {compression!r}")
    if fmt == "parquet" and compression != "none":
        raise ScafError("CONFIG_INVALID", f"{name}: parquet files carry their own compression; "
                                          "set compression to 'none'")
    return FileSpec(path=str(Path(path).resolve()), name=name, format=fmt, compression=compression,
                    columns=dict(columns), constants=dict(constants or {}))


def load_catalog(path) -> list[FileSpec]:
    """catalog.json -> ordered list of input files. Order defines row_id."""
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ScafError("NOT_FOUND", f"catalog {path} does not exist") from None
    except (OSError, ValueError) as exc:
        raise ScafError("CONFIG_INVALID", f"catalog {path} is not readable JSON: {exc}") from exc
    what = f"catalog {path}"
    if not isinstance(data, dict):
        raise ScafError("CONFIG_INVALID", f"{what} must be a JSON object")
    _reject_unknown(data, {"files", "columns"}, what)
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ScafError("CONFIG_INVALID", f"{what}: 'files' must be a non-empty list")
    columns = {"source_id": "source_id", "vendor_id": "vendor_id", "smiles": "smiles"}
    given = data.get("columns", {}) or {}
    if not isinstance(given, dict):
        raise ScafError("CONFIG_INVALID", f"{what}: 'columns' must be an object")
    _reject_unknown(given, set(columns), f"{what}: columns")
    columns.update(given)
    specs: list[FileSpec] = []
    seen: set[str] = set()
    for i, entry in enumerate(files):
        if isinstance(entry, str):
            entry = {"path": entry}
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ScafError("CONFIG_INVALID", f"{what}: files[{i}] needs a string 'path'")
        _reject_unknown(entry, {"path", "format", "compression", "source_id"}, f"{what}: files[{i}]")
        name = entry["path"]
        if name in seen:
            raise ScafError("CONFIG_INVALID", f"{what}: file {name!r} is listed twice")
        seen.add(name)
        constants = {}
        if "source_id" in entry:
            if not isinstance(entry["source_id"], str) or not entry["source_id"]:
                raise ScafError("CONFIG_INVALID", f"{what}: files[{i}].source_id must be a non-empty string")
            constants["source_id"] = entry["source_id"]
        specs.append(make_file_spec((path.parent / name), name, columns, entry.get("format"),
                                    entry.get("compression"), constants))
    return specs
