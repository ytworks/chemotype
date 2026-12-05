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
import time

from .errors import ScafError

# When is a device "idle", i.e. safe for --gpu-devices auto to take?
# 1. No compute process is running on it. NVML reports those on the host; inside a
#    container it reports none (other containers' processes are in other PID
#    namespaces), so this alone is not enough.
# 2. Its memory use is at the level of an unused device. A job that holds a few GiB of
#    a 96 GiB card is using the card, however small that is as a fraction.
# 3. It is not computing right now.
# A device that fails any of these can still be named explicitly with --gpu-devices.
IDLE_MAX_USED_MB = 1024
IDLE_MAX_UTILIZATION = 5

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Process(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used_memory", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


def _compute_processes(lib, handle) -> int | None:
    """Number of compute processes of *other* programs on a device, or None if NVML cannot say."""
    func = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
    if func is None:
        return None
    count = ctypes.c_uint(0)
    status = func(handle, ctypes.byref(count), None)
    if status == 0:
        return 0
    if status != 7:                     # 7 = INSUFFICIENT_SIZE: there are `count` processes
        return None
    for _ in range(3):                  # the list can grow between the two calls
        capacity = count.value + 8
        infos = (_Process * capacity)()
        count = ctypes.c_uint(capacity)
        status = func(handle, ctypes.byref(count), infos)
        if status == 0:
            return sum(1 for i in range(count.value) if infos[i].pid != os.getpid())
        if status != 7:
            return None
    return int(count.value)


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
            utilization = _Utilization()
            has_util = lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(utilization)) == 0
            devices.append({"name": name.value.decode("utf-8", "replace"),
                            "uuid": uuid.value.decode("ascii", "replace"),
                            "memory_total_mb": memory.total // (1 << 20),
                            "memory_used_mb": memory.used // (1 << 20),
                            "utilization_percent": int(utilization.gpu) if has_util else None,
                            "compute_processes": _compute_processes(lib, handle)})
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
        if token.isdigit():
            if int(token) < len(devices):
                match = devices[int(token)]
        elif token.startswith("GPU-"):
            hits = [d for d in devices if d["uuid"].startswith(token)]
            match = hits[0] if len(hits) == 1 else None
        elif token:
            # MIG instances ("MIG-<uuid>", "MIG-GPU-<uuid>/<gi>/<ci>") and anything else CUDA
            # may understand: this list of whole GPUs cannot describe them. Let CUDA enumerate.
            return None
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
                            "memory_used_mb": (total - free) // (1 << 20),
                            "utilization_percent": None, "compute_processes": None})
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
        record = {"index": index, **device, **idle_state(device)}
        if index in _HELD and not record["idle"]:
            record.update(_held_state(index, device))
        out.append(record)
    return out


# A device this process already runs on shows this process's own memory, and NVML inside
# a container cannot tell whose memory it is. So for such a device the process's own
# footprint is subtracted - what its memory pool holds plus an allowance for its CUDA
# context - and everything beyond that is treated as somebody else's, exactly like on any
# other device. Utilization is judged as it is: at selection time this process is not
# computing, so load on the device is not its own (a brief wait lets its last kernel
# drain from NVML's moving average).
OWN_CONTEXT_MB = 1024
HELD_SETTLE_S = 2.0
HELD_POLL_S = 0.25
_HELD: dict = {}            # device -> function returning the bytes this process's pool holds there


def mark_held(device: int, pool_bytes=lambda: 0) -> None:
    """Called when this process creates its CUDA context on a device."""
    _HELD[device] = pool_bytes


def _settled_utilization(index: int, first: int) -> int:
    utilization = first
    waited = 0.0
    while utilization > IDLE_MAX_UTILIZATION and waited < HELD_SETTLE_S:
        time.sleep(HELD_POLL_S)
        waited += HELD_POLL_S
        nvml = _nvml_devices()
        devices = _apply_visible(nvml) if nvml is not None else None
        if not devices or index >= len(devices) or devices[index].get("utilization_percent") is None:
            break
        utilization = devices[index]["utilization_percent"]
    return utilization


def _held_state(index: int, device: dict) -> dict:
    """Idle state of a device this process already uses: only load beyond its own counts."""
    try:
        own_mb = int(_HELD[index]()) >> 20
    except Exception:
        own_mb = 0
    reasons = []
    if device.get("compute_processes"):
        reasons.append(f"{device['compute_processes']} compute process(es) of other programs running")
    beyond = device["memory_used_mb"] - own_mb - OWN_CONTEXT_MB
    if beyond > IDLE_MAX_USED_MB:
        reasons.append(f"{beyond} MiB of memory in use beyond this process's own")
    utilization = device.get("utilization_percent") or 0
    if utilization > IDLE_MAX_UTILIZATION:
        utilization = _settled_utilization(index, utilization)
        if utilization > IDLE_MAX_UTILIZATION:
            reasons.append(f"{utilization}% utilization that is not this process's")
    return {"idle": not reasons, "busy_reason": "; ".join(reasons) or None, "held_by_this_process": True}


def idle_state(device: dict) -> dict:
    """{"idle": bool, "busy_reason": why not} for one device record."""
    reasons = []
    if device.get("compute_processes"):
        reasons.append(f"{device['compute_processes']} compute process(es) running")
    if device["memory_used_mb"] > IDLE_MAX_USED_MB:
        reasons.append(f"{device['memory_used_mb']} MiB of memory in use")
    if (device.get("utilization_percent") or 0) > IDLE_MAX_UTILIZATION:
        reasons.append(f"{device['utilization_percent']}% utilization")
    return {"idle": not reasons, "busy_reason": "; ".join(reasons) or None}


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
