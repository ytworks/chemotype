"""GPU inventory and device selection.

Devices are listed through NVML (ctypes), which reads names and memory usage
without creating a CUDA context on any device - important on shared machines,
where touching a GPU that somebody else is using is not acceptable. If NVML is
not loadable, CuPy is asked instead (that does create contexts).

Device numbers used everywhere in scaf are CUDA indices: positions in the list
of devices this process may use, after CUDA_VISIBLE_DEVICES and the container
runtime have filtered them. CUDA_DEVICE_ORDER is forced to PCI_BUS_ID so that
those positions agree with NVML's order.
"""

from __future__ import annotations

import ctypes
import os

from .errors import ScafError

# A device counts as idle when less than this fraction of its memory is in use.
IDLE_USED_FRACTION = 0.05

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _nvml_devices() -> list[dict] | None:
    """Every device NVML can see, in PCI order; None if NVML cannot be used."""
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    try:
        if lib.nvmlInit_v2() != 0:
            return None
    except AttributeError:
        return None
    try:
        count = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return None
        devices = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
                return None
            name = ctypes.create_string_buffer(96)
            uuid = ctypes.create_string_buffer(96)
            memory = _Memory()
            if lib.nvmlDeviceGetName(handle, name, 96) != 0 or lib.nvmlDeviceGetUUID(handle, uuid, 96) != 0 \
                    or lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
                return None
            devices.append({"name": name.value.decode("utf-8", "replace"),
                            "uuid": uuid.value.decode("ascii", "replace"),
                            "memory_total_mb": memory.total // (1 << 20),
                            "memory_used_mb": memory.used // (1 << 20)})
        return devices
    finally:
        lib.nvmlShutdown()


def _apply_visible(devices: list[dict]) -> list[dict] | None:
    """Reduce NVML's list to what CUDA will enumerate, in CUDA index order."""
    if os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID") != "PCI_BUS_ID":
        return None                      # CUDA's order is then not NVML's; do not guess
    spec = os.environ.get("CUDA_VISIBLE_DEVICES")
    if spec is None:
        return devices
    visible = []
    for token in (t.strip() for t in spec.split(",")):
        match = None
        if token.isdigit() and int(token) < len(devices):
            match = devices[int(token)]
        elif token.startswith("GPU-"):
            hits = [d for d in devices if d["uuid"].startswith(token)]
            match = hits[0] if len(hits) == 1 else None
        if match is None or match in visible:
            break                        # CUDA stops at the first invalid entry
        visible.append(match)
    return visible


def _cupy_devices() -> list[dict]:
    try:
        import cupy
    except Exception as exc:
        raise ScafError("GPU_UNAVAILABLE", f"CuPy is not importable: {exc}",
                        hint="Use the GPU image (docker build --build-arg VARIANT=gpu) or "
                             "`pip install chemotype[gpu]`, or run with --engine cpu.") from exc
    try:
        devices = []
        for index in range(cupy.cuda.runtime.getDeviceCount()):
            free, total = cupy.cuda.Device(index).mem_info
            devices.append({"name": None, "uuid": None, "memory_total_mb": total // (1 << 20),
                            "memory_used_mb": (total - free) // (1 << 20)})
        return devices
    except Exception as exc:
        raise ScafError("GPU_UNAVAILABLE", f"no usable CUDA device: {exc}",
                        hint="Check the driver with nvidia-smi and that the container was started "
                             "with --gpus, or run with --engine cpu.") from exc


def visible_devices() -> list[dict]:
    """Devices this process may use, indexed as CUDA will index them, with current usage."""
    devices = None
    nvml = _nvml_devices()
    if nvml is not None:
        devices = _apply_visible(nvml)
    if devices is None:
        devices = _cupy_devices()
    out = []
    for index, device in enumerate(devices):
        used = device["memory_used_mb"] / device["memory_total_mb"] if device["memory_total_mb"] else 1.0
        out.append({"index": index, **device, "idle": used < IDLE_USED_FRACTION})
    return out


def select_devices(spec: str = "auto", count: int = 1, devices: list[dict] | None = None) -> list[int]:
    """Resolve --gpu-devices / --gpu-count to a list of CUDA indices.

    ``auto`` takes up to ``count`` idle devices (most free memory first) and
    never one that is in use. An explicit list such as ``0,1`` is taken as
    given, busy or not.
    """
    devices = visible_devices() if devices is None else devices
    if not devices:
        raise ScafError("GPU_UNAVAILABLE", "no CUDA device is visible to this process",
                        hint="With Docker pass --gpus (for example --gpus '\"device=0\"'). "
                             "Otherwise run with --engine cpu.")
    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        if count < 1:
            raise ScafError("USAGE", "--gpu-count must be at least 1")
        idle = [d for d in devices if d["idle"]]
        if not idle:
            raise ScafError(
                "GPU_UNAVAILABLE", f"all {len(devices)} visible GPU(s) are in use by other processes",
                hint="Wait, or name devices explicitly with --gpu-devices (for example 0) to share "
                     "one, or run with --engine cpu.",
                details={"devices": devices})
        idle.sort(key=lambda d: (-(d["memory_total_mb"] - d["memory_used_mb"]), d["index"]))
        return sorted(d["index"] for d in idle[:count])
    try:
        chosen = [int(token) for token in spec.split(",") if token.strip() != ""]
    except ValueError:
        raise ScafError("USAGE", f"--gpu-devices must be 'auto' or a list like 0,1 - got {spec!r}") from None
    if not chosen or len(set(chosen)) != len(chosen) or any(not 0 <= i < len(devices) for i in chosen):
        raise ScafError("USAGE", f"--gpu-devices {spec!r} does not name distinct visible devices",
                        hint=f"{len(devices)} device(s) are visible, numbered from 0.",
                        details={"devices": devices})
    return chosen
