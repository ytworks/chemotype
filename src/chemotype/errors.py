"""Stable error codes. Every failure of the CLI maps to exactly one of these."""

from __future__ import annotations

# code -> (exit status, meaning). Exit statuses are part of the CLI contract.
ERROR_CODES: dict[str, tuple[int, str]] = {
    "USAGE": (2, "Bad command line: unknown command, missing or malformed argument."),
    "INPUT_INVALID": (3, "An input file is missing, unreadable, or violates the input contract "
                         "(missing column, empty or duplicate seed_id, ...)."),
    "CONFIG_INVALID": (4, "A config file (chem.yml, run.yml, catalog.json) has a bad key or value."),
    "CONFIG_MISMATCH": (5, "Chemistry/fingerprint digests of the artifacts being combined differ, "
                           "or the installed RDKit differs from the pinned one."),
    "CHECKSUM_CHANGED": (6, "An input file changed since the snapshot or the interrupted run was started."),
    "INDEX_CORRUPT": (7, "A persisted artifact is unpublished, truncated, or internally inconsistent."),
    "NO_VALID_REFERENCES": (8, "No reference compound survived normalization."),
    "OUTPUT_EXISTS": (9, "The output location already holds something this command will not overwrite."),
    "NOT_FOUND": (10, "A path or a group id given on the command line does not exist."),
    "GPU_UNAVAILABLE": (11, "The GPU engine was requested but CuPy or a CUDA device is not usable."),
    "VERIFY_FAILED": (12, "`scaf verify` found at least one failed consistency check."),
    "IO_ERROR": (13, "The operating system refused a read or write (disk full, permission denied, "
                     "path not a directory, ...). Nothing was published; fix the cause and rerun the "
                     "same command to resume."),
    "SELFTEST_FAILED": (14, "`scaf doctor` ran its built-in example and a step failed or gave a wrong result."),
    "CHEMISTRY_BROKEN": (15, "RDKit on this machine fails scaf's built-in chemistry check (a known molecule "
                             "does not give its known scaffold or fingerprint). Nothing was processed."),
    "INTERNAL": (70, "Unexpected failure inside scaf. This is a bug."),
    "INTERRUPTED": (130, "The run was stopped by Ctrl-C or SIGTERM. Rerun the same command to resume "
                         "from the finished tasks."),
}


class ScafError(Exception):
    """A failure with a stable machine-readable code and an actionable hint."""

    def __init__(self, code: str, message: str, hint: str | None = None, details: dict | None = None):
        if code not in ERROR_CODES:
            raise ValueError(f"unknown error code {code}")
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details or {}

    def __reduce__(self):
        # Keep all fields when the error crosses a process boundary.
        return (ScafError, (self.code, self.message, self.hint, self.details))

    @property
    def exit_status(self) -> int:
        return ERROR_CODES[self.code][0]

    def to_json(self) -> dict:
        err: dict = {"code": self.code, "message": self.message}
        if self.hint:
            err["hint"] = self.hint
        if self.details:
            err["details"] = self.details
        return err
