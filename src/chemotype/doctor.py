"""`scaf doctor`: is this installation able to do its job, and with what?

Reports versions, the CPU kernel in use, every visible GPU with its current
memory use (read through NVML, without touching the devices), and runs the
worked example of the design document end to end in a temporary directory.
A missing GPU is reported, not treated as a failure.
"""

from __future__ import annotations

import os
import platform
import shutil
import tempfile
from pathlib import Path

from . import __version__, chem, gpuinfo, kernel_cpu
from .errors import ScafError

SEEDS = "seed_id\tsmiles\nS01\tCc1ccccc1\n"
EXTERNAL = ("source_id\tvendor_id\tsmiles\n"
            "demo\tC01\tOc1ccccc1\ndemo\tC02\tCCc1ccccc1\ndemo\tC03\tc1ccncc1\ndemo\tC04\tC1CCCCC1\n")
# (vendor_id, reason_names, reduced score) expected with threshold 0.75 and AROM_CH_N_1.
EXPECTED = [("C01", "IDENTITY+SIMILARITY", (1, 1)), ("C02", "IDENTITY+SIMILARITY", (1, 1)),
            ("C03", "ONE_EDIT", (1, 3))]


def _versions() -> dict:
    import numpy
    import pyarrow
    out = {"scaf": __version__, "python": platform.python_version(), "rdkit": chem.rdkit_version(),
           "numpy": numpy.__version__, "pyarrow": pyarrow.__version__, "cupy": None}
    try:
        import cupy
        out["cupy"] = cupy.__version__
    except Exception:
        pass
    return out


def gpu_report(compile_check: bool = True) -> dict:
    report: dict = {"usable": False, "devices": []}
    try:
        import cupy  # noqa: F401
    except Exception as exc:
        report["reason"] = f"CuPy is not installed ({type(exc).__name__}); this is the CPU build"
        return report
    try:
        devices = gpuinfo.visible_devices()
    except ScafError as exc:
        report["reason"] = exc.message
        return report
    report["devices"] = devices
    if not devices:
        report["reason"] = "no CUDA device is visible (with Docker, pass --gpus)"
        return report
    idle = [d["index"] for d in devices if d["idle"]]
    report["idle_devices"] = idle
    if not idle:
        report["reason"] = "every visible GPU is in use by another process"
        return report
    if compile_check:
        try:
            from . import kernel_gpu
            kernel_gpu.use_device(idle[0])
            report["kernel_compiled_on_device"] = idle[0]
        except ScafError as exc:
            report["reason"] = exc.message
            return report
    report["usable"] = True
    return report


def _selftest(gpu_usable: bool, gpu_device: int | None, log) -> dict:
    import pyarrow.parquet as pq

    from .config import load_catalog, load_chem_config, load_run_config
    from .export import run_export
    from .index_build import run_build
    from .queries import run_cluster
    from .scan import run_scan
    from .search import run_search
    from .verify import run_verify

    steps: list[dict] = []
    root = Path(tempfile.mkdtemp(prefix="scaf-doctor-"))
    try:
        (root / "seeds.tsv").write_text(SEEDS)
        (root / "external.tsv").write_text(EXTERNAL)
        (root / "catalog.json").write_text('{"files": [{"path": "external.tsv"}]}')
        run_cfg = load_run_config(None, "0.75", ["AROM_CH_N_1"])
        quiet = lambda *a, **k: None  # noqa: E731

        def step(name: str, func) -> bool:
            try:
                detail = func()
                steps.append({"step": name, "ok": True, **({"detail": detail} if detail else {})})
                return True
            except Exception as exc:
                code = exc.code if isinstance(exc, ScafError) else type(exc).__name__
                steps.append({"step": name, "ok": False, "error": f"{code}: {exc}"})
                return False

        def rows_of(run: Path, out: Path) -> list:
            run_export(run, "compounds", out, log=quiet)
            rows = pq.read_table(out / "G0001.parquet").to_pylist()
            got = []
            for r in rows:
                from math import gcd
                g = gcd(r["score_num"], r["score_den"])
                got.append((r["vendor_id"], r["reason_names"], (r["score_num"] // g, r["score_den"] // g)))
            if got != EXPECTED:
                raise AssertionError(f"expected {EXPECTED}, got {got}")
            return got

        ok = step("cluster", lambda: run_cluster(root / "seeds.tsv", load_chem_config(None), root / "q") and None)
        ok = ok and step("build", lambda: run_build(load_catalog(root / "catalog.json"), load_chem_config(None),
                                                    root / "index", workers=1, log=quiet) and None)
        ok = ok and step("search (cpu)", lambda: run_search(root / "q", root / "index", run_cfg, root / "cpu",
                                                            engine="cpu", workers=1, log=quiet) and None)
        ok = ok and step("export and check the expected rows", lambda: rows_of(root / "cpu", root / "x-cpu") and None)
        ok = ok and step("scan", lambda: run_scan(root / "q", load_catalog(root / "catalog.json"), run_cfg,
                                                  root / "scan", workers=1, log=quiet) and None)
        ok = ok and step("scan gives the same rows", lambda: rows_of(root / "scan", root / "x-scan") and None)
        ok = ok and step("verify", lambda: [run_verify(root / p, deep=True) for p in ("q", "index", "cpu", "scan")]
                         and None)
        if ok and gpu_usable:
            def gpu_search():
                run_search(root / "q", root / "index", run_cfg, root / "gpu", engine="gpu", workers=1, log=quiet,
                           gpu_devices=str(gpu_device))
                for name in ("group_hits.parquet", "edit_evidence.parquet", "group_counts.parquet"):
                    if (root / "gpu" / name).read_bytes() != (root / "cpu" / name).read_bytes():
                        raise AssertionError(f"{name} differs between the gpu and cpu engines")
            ok = step("search (gpu) is byte-identical to cpu", gpu_search)
        elif ok:
            steps.append({"step": "search (gpu)", "ok": None, "detail": "skipped: no usable GPU"})
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return {"passed": all(s["ok"] is not False for s in steps), "steps": steps}


def run_doctor(selftest: bool = True, log=lambda *a, **k: None) -> dict:
    from .cli import default_workers
    gpu = gpu_report(compile_check=True)
    report = {
        "versions": _versions(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": {"logical_cpus": os.cpu_count(), "default_workers": default_workers()},
        "cpu_kernel": kernel_cpu.kernel_info(),
        "gpu": gpu,
        "engines": {"cpu": True, "gpu": gpu["usable"], "reference": True},
    }
    advice = []
    if not report["cpu_kernel"]["native_built"]:
        advice.append("The native CPU kernel is not built; searches use the slower NumPy kernel. "
                      "Install with a C compiler available, or use the Docker image.")
    if not gpu["usable"]:
        advice.append(f"GPU engine not usable: {gpu.get('reason', 'unknown')}. --engine cpu works; "
                      "--engine auto falls back to it.")
    elif any(not d["idle"] for d in gpu["devices"]):
        busy = [d["index"] for d in gpu["devices"] if not d["idle"]]
        advice.append(f"GPU(s) {busy} are in use (see busy_reason); --gpu-devices auto avoids them.")
    report["advice"] = advice
    try:
        chem.self_check()
        report["chemistry"] = {"ok": True}
    except ScafError as exc:
        # The most important thing doctor can find: nothing else can work.
        report["chemistry"] = {"ok": False, "error": exc.message}
        raise ScafError(exc.code, exc.message, hint=exc.hint, details=report) from exc
    if selftest:
        idle = gpu.get("idle_devices") or [None]
        report["selftest"] = _selftest(gpu["usable"], idle[0], log)
        if not report["selftest"]["passed"]:
            raise ScafError("SELFTEST_FAILED", "the built-in example did not give the expected result",
                            hint="See details.selftest.steps for the failing step.", details=report)
    return report
