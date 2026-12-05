import pytest

from chemotype import gpuinfo
from chemotype.errors import ScafError
from helpers import scaf


def dev(index, used_mb, total_mb=96000, processes=0, utilization=0):
    record = {"index": index, "name": "X", "uuid": f"GPU-{index}", "memory_total_mb": total_mb,
              "memory_used_mb": used_mb, "compute_processes": processes, "utilization_percent": utilization}
    return {**record, **gpuinfo.idle_state(record)}


def test_doctor_reports_environment_and_runs_the_example(capsys):
    res = scaf(capsys, "doctor")
    assert res["selftest"]["passed"] is True
    steps = {s["step"]: s["ok"] for s in res["selftest"]["steps"]}
    assert steps["search (cpu)"] and steps["scan gives the same rows"] and steps["verify"]
    assert res["cpu_kernel"]["active"] in ("native", "numpy")
    assert res["versions"]["rdkit"] and res["engines"]["cpu"] is True
    if res["gpu"]["usable"]:
        assert steps["search (gpu) is byte-identical to cpu"] is True
    else:
        assert res["gpu"]["reason"] and steps["search (gpu)"] is None
        assert any("GPU engine not usable" in a for a in res["advice"])
    quick = scaf(capsys, "doctor", "--skip-selftest")
    assert "selftest" not in quick


def test_auto_takes_only_idle_devices_most_free_first():
    devices = [dev(0, 92000), dev(1, 41000), dev(2, 0), dev(3, 300), dev(4, 0)]
    assert gpuinfo.select_devices("auto", 1, devices) == [2]
    assert gpuinfo.select_devices("auto", 2, devices) == [2, 4]
    assert gpuinfo.select_devices("auto", 9, devices) == [2, 3, 4]      # never a busy one
    with pytest.raises(ScafError) as err:
        gpuinfo.select_devices("auto", 1, [dev(0, 92000), dev(1, 41000)])
    assert err.value.code == "GPU_UNAVAILABLE" and "in use" in err.value.message
    assert err.value.details["devices"][0]["memory_used_mb"] == 92000


def test_explicit_devices_are_taken_as_given_and_validated():
    devices = [dev(0, 92000), dev(1, 0)]
    assert gpuinfo.select_devices("0", 1, devices) == [0]                 # sharing a busy device is allowed
    assert gpuinfo.select_devices("1,0", 1, devices) == [1, 0]
    for bad in ("2", "0,0", "x", ","):
        with pytest.raises(ScafError) as err:
            gpuinfo.select_devices(bad, 1, devices)
        assert err.value.code == "USAGE"
    with pytest.raises(ScafError) as err:
        gpuinfo.select_devices("auto", 1, [])
    assert err.value.code == "GPU_UNAVAILABLE"


def test_cuda_visible_devices_mapping(monkeypatch):
    nvml = [{"name": "X", "uuid": f"GPU-aaaa{i}", "memory_total_mb": 1000, "memory_used_mb": 0} for i in range(4)]
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert gpuinfo._apply_visible(nvml) == nvml
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert [d["uuid"] for d in gpuinfo._apply_visible(nvml)] == ["GPU-aaaa2", "GPU-aaaa0"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa3,1")
    assert [d["uuid"] for d in gpuinfo._apply_visible(nvml)] == ["GPU-aaaa3", "GPU-aaaa1"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,9,2")                    # CUDA stops at the invalid entry
    assert [d["uuid"] for d in gpuinfo._apply_visible(nvml)] == ["GPU-aaaa1"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpuinfo._apply_visible(nvml) == []
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    assert gpuinfo._apply_visible(nvml) is None                            # order unknown: do not guess


def test_auto_engine_falls_back_to_cpu_without_a_gpu(capsys, tmp_path):
    from chemotype import kernel_gpu
    try:
        kernel_gpu.CupyBackend()
        pytest.skip("a CUDA device is present")
    except ScafError:
        pass
    from helpers import write_catalog, write_tsv
    write_tsv(tmp_path / "seeds.tsv", ["seed_id", "smiles"], [["S1", "Cc1ccccc1"]])
    write_tsv(tmp_path / "ext.tsv", ["source_id", "vendor_id", "smiles"], [["x", "V1", "Oc1ccccc1"]])
    write_catalog(tmp_path / "catalog.json", [{"path": "ext.tsv"}])
    scaf(capsys, "cluster", "--seeds", tmp_path / "seeds.tsv", "--out", tmp_path / "q")
    scaf(capsys, "build", "--catalog", tmp_path / "catalog.json", "--out", tmp_path / "i", "--workers", 1)
    res = scaf(capsys, "search", "--queries", tmp_path / "q", "--index", tmp_path / "i", "--engine", "auto",
               "--out", tmp_path / "run")
    assert res["engine"] == "cpu" and res["engine_requested"] == "auto" and res["engine_reason"].startswith("auto:")
