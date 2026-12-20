"""Video memory readers for the chat's side panel (gpumem.py)."""

import pytest

import gpumem

GiB = gpumem.GiB


def test_snapshot_sums_per_process_and_splits_the_npu():
    adapter = {"name": "780M", "luid": "0x0_0xe959", "dedicated": GiB, "shared": 15 * GiB, "budget": 15 * GiB}
    usage = {(10, "0x0_0xe959"): 3 * GiB, (10, "0x0_0x109a3"): GiB, (20, "0x0_0xe959"): GiB, (30, "0x0_0xe959"): 0}
    s = gpumem.snapshot(usage=usage, adapter=adapter, names={10: "python.exe", 20: "dwm.exe"})
    assert s["gpu_used"] == 4 * GiB and s["npu_used"] == GiB and s["budget"] == 15 * GiB
    assert s["processes"] == [{"pid": 10, "name": "python.exe", "bytes": 4 * GiB},
                              {"pid": 20, "name": "dwm.exe", "bytes": GiB}]


def test_live_readers_on_this_machine():
    try:
        ads = gpumem.adapters()
    except OSError:
        pytest.skip("no DXGI")
    assert ads and all(a["shared"] > 0 for a in ads)
    procs = gpumem.processes()
    assert procs and any(name.lower() == "explorer.exe" for name, _ in procs.values())
