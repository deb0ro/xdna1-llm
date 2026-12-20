"""Video memory on Windows: how much one process may use and who holds it,
for the chat's side panel (sysmon.py). The NPU's buffers count against the
same WDDM budget as the iGPU's.

  - Budget: IDXGIAdapter3::QueryVideoMemoryInfo, local segment: what Windows
    lets one process use on the iGPU (15.58 GiB on a 32 GB Radeon 780M
    machine). Capacity (DXGI_ADAPTER_DESC1 dedicated + shared) is a little more.
  - Usage: the PDH counters "GPU Process Memory(*)" Dedicated / Shared Usage,
    per process and adapter (what Task Manager shows), with process names.
    Memory of other adapters than the iGPU is reported as the NPU's.

    snap = gpumem.snapshot()                  # budget, NPU, processes
"""

import ctypes
import os
import uuid
from ctypes import wintypes

GiB = 1 << 30
class _LUID(ctypes.Structure):
    _fields_ = [("Low", wintypes.DWORD), ("High", wintypes.LONG)]


class _Vmi(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]


def _guid(s):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)


class _Desc1(ctypes.Structure):
    _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID), ("Flags", wintypes.UINT)]


def _call(obj, index, *args, argtypes=()):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])(obj, *args)


def _release(obj):
    _call(obj, 2)


def adapters():
    """[{name, luid, dedicated, shared, budget}] of the hardware display adapters
    (DXGI; the NPU is a compute-only adapter and not listed)."""
    iid = _guid("770aae78-f26f-4dba-a829-253c83d1b387")              # IDXGIFactory1
    iid3 = _guid("645967a4-1392-4310-a798-8053ce3e93fd")             # IDXGIAdapter3
    factory = ctypes.c_void_p()
    if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        raise OSError("CreateDXGIFactory1 failed")
    out = []
    try:
        i = 0
        while True:
            ad = ctypes.c_void_p()
            if _call(factory, 12, i, ctypes.byref(ad),                 # IDXGIFactory1::EnumAdapters1
                     argtypes=(wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))) != 0:
                break
            d = _Desc1()
            _call(ad, 10, ctypes.byref(d), argtypes=(ctypes.POINTER(_Desc1),))   # IDXGIAdapter1::GetDesc1
            budget, a3 = None, ctypes.c_void_p()
            if _call(ad, 0, ctypes.byref(iid3), ctypes.byref(a3),
                     argtypes=(ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))) == 0:
                v = _Vmi()
                if _call(a3, 14, 0, 0, ctypes.byref(v),               # QueryVideoMemoryInfo(node 0, LOCAL)
                         argtypes=(wintypes.UINT, ctypes.c_int, ctypes.POINTER(_Vmi))) == 0:
                    budget = v.Budget
                _release(a3)
            _release(ad)
            i += 1
            if d.Flags & 2:                                            # DXGI_ADAPTER_FLAG_SOFTWARE
                continue
            out.append({"name": d.Description,
                        "luid": f"0x{d.AdapterLuid.High & 0xffffffff:08x}_0x{d.AdapterLuid.Low:08x}",
                        "dedicated": d.DedicatedVideoMemory, "shared": d.SharedSystemMemory,
                        "budget": budget})
    finally:
        _release(factory)
    return out


def processes():
    """{pid: (exe name, working set bytes)} of all processes, from
    NtQuerySystemInformation (what Task Manager reads: also protected ones
    such as dwm.exe or vmmemWSL, which cannot be opened)."""
    nt = ctypes.windll.ntdll
    size = 1 << 20
    while True:
        buf = ctypes.create_string_buffer(size)
        need = wintypes.ULONG()
        st = nt.NtQuerySystemInformation(5, buf, size, ctypes.byref(need)) & 0xFFFFFFFF   # SystemProcessInformation
        if st != 0xC0000004:                                       # STATUS_INFO_LENGTH_MISMATCH
            break
        size = max(size * 2, need.value + (64 << 10))
    if st != 0:
        return {}
    out, off, base = {}, 0, ctypes.addressof(buf)
    while True:                                                    # SYSTEM_PROCESS_INFORMATION, x64 offsets
        nxt = ctypes.c_uint32.from_address(base + off).value
        n_bytes = ctypes.c_uint16.from_address(base + off + 56).value
        ptr = ctypes.c_void_p.from_address(base + off + 64).value
        pid = ctypes.c_void_p.from_address(base + off + 80).value or 0
        ws = ctypes.c_size_t.from_address(base + off + 144).value
        name = ctypes.wstring_at(ptr, n_bytes // 2) if ptr else ("System Idle" if pid == 0 else "System")
        out[pid] = (name, ws)
        if not nxt:
            return out
        off += nxt


def process_names():
    return {pid: name for pid, (name, _) in processes().items()}


def ram_holders(top=5, min_bytes=300 << 20):
    """The processes with the largest working sets: [(name, bytes)]."""
    rows = sorted(((ws, name) for name, ws in processes().values() if ws >= min_bytes), reverse=True)
    return [(name, ws) for ws, name in rows[:top]]


PROCESS_COUNTERS = {"proc_ded": r"\GPU Process Memory(*)\Dedicated Usage",
                    "proc_sh": r"\GPU Process Memory(*)\Shared Usage"}


def _usage(pdh=None):
    """{(pid, luid): bytes} from the GPU Process Memory counters (of ``pdh``, a
    collected sysmon._Pdh that has PROCESS_COUNTERS, or a query of its own)."""
    import re

    import sysmon
    if pdh is None:
        pdh = sysmon._Pdh()
        for key, path in PROCESS_COUNTERS.items():
            pdh.add(key, path)
        pdh.collect()
    name = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys", re.I)
    out = {}
    for key in PROCESS_COUNTERS:
        for inst, value in pdh.array(key).items():
            m = name.search(inst)
            if m:
                k = (int(m.group(1)), m.group(2).lower())
                out[k] = out.get(k, 0) + int(value)
    return out


def snapshot(top=8, usage=None, adapter=None, names=None):
    """The iGPU's capacity and who holds video memory (iGPU and NPU together:
    their buffers share the same system memory budget). usage / adapter /
    names are for tests."""
    adapter = adapter or next(iter(adapters()), None)
    if adapter is None:
        raise OSError("no hardware display adapter")
    usage = _usage() if usage is None else usage
    procs = {}
    gpu_used = other_used = 0
    for (pid, luid), b in usage.items():
        if luid == adapter["luid"]:
            gpu_used += b
        else:
            other_used += b                                            # the NPU (and any other adapter)
        procs[pid] = procs.get(pid, 0) + b
    capacity = adapter["dedicated"] + adapter["shared"]
    budget = adapter.get("budget") or capacity
    names = process_names() if names is None else names
    used = gpu_used + other_used
    biggest = sorted(procs.items(), key=lambda kv: -kv[1])[:top]
    return {"adapter": adapter["name"], "capacity": capacity, "budget": budget, "used": used, "gpu_used": gpu_used,
            "npu_used": other_used, "free": max(0, capacity - used),
            "processes": [{"pid": pid, "name": names.get(pid, f"pid {pid}"),
                           "bytes": b} for pid, b in biggest if b > 0]}


if __name__ == "__main__":
    s = snapshot()
    print(f"{s['adapter']}: budget {s['budget'] / GiB:.2f} GiB, capacity {s['capacity'] / GiB:.2f}, used {s['used'] / GiB:.2f} "
          f"(iGPU {s['gpu_used'] / GiB:.2f}, NPU/other {s['npu_used'] / GiB:.2f}), free {s['free'] / GiB:.2f}")
    for p in s["processes"]:
        print(f"  {p['bytes'] / 2**20:7.0f} MiB  {p['name']} ({p['pid']})")
