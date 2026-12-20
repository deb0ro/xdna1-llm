"""System load sampler for the chat's live charts (Windows, no dependencies).

CPU comes from the PDH counter ``\\Processor Information(_Total)\\% Processor
Utility`` (what Task Manager shows), RAM from GlobalMemoryStatusEx. The iGPU
and the NPU are both WDDM/MCDM adapters with ``GPU Engine`` counters, one
instance per (process, adapter LUID, engine); like Task Manager, an adapter's
load is the busiest of its engines, each engine summed over processes. The
NPU is the adapter whose only engines are compute engines; the iGPU is the
one with 3D, copy and video engines.
"""

import ctypes
import re
import threading
import time
import uuid
from collections import deque
from ctypes import wintypes

PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_NOCAP100 = 0x00008000
PDH_MORE_DATA = 0x800007D2
_ENGINE = re.compile(r"luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+_eng_(\d+)_engtype_(.*)$", re.I)
_ADAPTER = re.compile(r"luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+$", re.I)


class _Value(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("_pad", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _Value)]


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _Pdh:
    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh")
        self.query = wintypes.HANDLE()
        self._check(self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)))
        self.counters = {}

    @staticmethod
    def _check(status):
        if status & 0xFFFFFFFF not in (0, PDH_MORE_DATA):
            raise OSError(f"PDH error 0x{status & 0xFFFFFFFF:08x}")

    def add(self, key, path):
        h = wintypes.HANDLE()
        self._check(self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(h)))
        self.counters[key] = h

    def collect(self):
        return self.pdh.PdhCollectQueryData(self.query) & 0xFFFFFFFF == 0

    def value(self, key):
        v = _Value()
        st = self.pdh.PdhGetFormattedCounterValue(self.counters[key], PDH_FMT_DOUBLE | PDH_FMT_NOCAP100,
                                                  None, ctypes.byref(v))
        return v.doubleValue if st & 0xFFFFFFFF == 0 else None

    def array(self, key):
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        st = self.pdh.PdhGetFormattedCounterArrayW(self.counters[key], fmt, ctypes.byref(size),
                                                   ctypes.byref(count), None) & 0xFFFFFFFF
        if st != PDH_MORE_DATA or not size.value:
            return {}
        buf = (ctypes.c_byte * size.value)()
        st = self.pdh.PdhGetFormattedCounterArrayW(self.counters[key], fmt, ctypes.byref(size),
                                                   ctypes.byref(count), buf) & 0xFFFFFFFF
        if st != 0:
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return {items[i].szName: items[i].FmtValue.doubleValue
                for i in range(count.value) if items[i].FmtValue.CStatus in (0, 1)}


HOLDERS_EVERY = 4                               # samples (2 s at 0.5 s)


class SystemMonitor:
    """Samples CPU/GPU/NPU/RAM every ``interval`` seconds in a daemon thread."""

    def __init__(self, interval=0.5, history=240, busy=lambda: False):
        self.interval, self.busy = interval, busy
        self.samples = deque(maxlen=history)
        self.seq = 0
        self.instance = uuid.uuid4().hex[:12]  # new after a restart: clients reset their cursor
        self.error = None
        self.npu_luid = self.gpu_luid = None
        self.memory = None                      # who holds video memory and RAM (every HOLDERS_EVERY samples)
        mem = self._mem()
        self.ram_total_gb = mem.ullTotalPhys / 2**30
        self._thread = threading.Thread(target=self._run, daemon=True, name="sysmon")
        self._thread.start()

    @staticmethod
    def _mem():
        m = _MemStatus()
        m.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m

    def _classify(self, engines):
        """Pick the NPU and iGPU LUIDs from the engine types each adapter exposes."""
        types = {}
        for name in engines:
            m = _ENGINE.search(name)
            if m:
                types.setdefault(m.group(1), set()).add(m.group(3).lower())
        for luid, ts in types.items():
            if ts and all(t.startswith("compute") for t in ts):
                self.npu_luid = luid
            elif any(t.startswith("video") for t in ts) and any(t == "3d" for t in ts):
                self.gpu_luid = luid

    @staticmethod
    def _adapter_load(engines, luid):
        per_engine = {}
        for name, value in engines.items():
            m = _ENGINE.search(name)
            if m and m.group(1) == luid:
                per_engine[m.group(2)] = per_engine.get(m.group(2), 0.0) + value
        return min(100.0, max(per_engine.values())) if per_engine else 0.0

    def _run(self):
        try:
            pdh = _Pdh()
            pdh.add("cpu", r"\Processor Information(_Total)\% Processor Utility")
            pdh.add("engine", r"\GPU Engine(*)\Utilization Percentage")
            pdh.add("dedicated", r"\GPU Adapter Memory(*)\Dedicated Usage")
            pdh.add("shared", r"\GPU Adapter Memory(*)\Shared Usage")
            import gpumem
            for key, path in gpumem.PROCESS_COUNTERS.items():
                pdh.add(key, path)
            try:
                adapter = next(iter(gpumem.adapters()), None)
            except OSError:
                adapter = None
            pdh.collect()
        except Exception as e:  # e.g. counters disabled: charts stay empty
            self.error = f"{type(e).__name__}: {e}"
            return
        while True:
            time.sleep(self.interval)
            try:
                pdh.collect()
                engines = pdh.array("engine")
                if self.npu_luid is None or self.gpu_luid is None:
                    self._classify(engines)
                mem_by_luid = {}
                for key in ("dedicated", "shared"):
                    for name, value in pdh.array(key).items():
                        m = _ADAPTER.search(name)
                        if m:
                            mem_by_luid[m.group(1)] = mem_by_luid.get(m.group(1), 0.0) + value
                mem = self._mem()
                if adapter is not None and self.seq % HOLDERS_EVERY == 0:
                    self.memory = self._holders(gpumem, pdh, adapter)
                self.seq += 1
                self.samples.append({
                    "seq": self.seq, "t": time.time(),
                    "cpu": round(min(100.0, pdh.value("cpu") or 0.0), 1),
                    "gpu": round(self._adapter_load(engines, self.gpu_luid), 1),
                    "npu": round(self._adapter_load(engines, self.npu_luid), 1),
                    "ram_gb": round((mem.ullTotalPhys - mem.ullAvailPhys) / 2**30, 2),
                    "ram_pct": mem.dwMemoryLoad,
                    "gpu_mem_gb": round(mem_by_luid.get(self.gpu_luid, 0.0) / 2**30, 2),
                    "npu_mem_mb": round(mem_by_luid.get(self.npu_luid, 0.0) / 2**20),
                    "busy": bool(self.busy()),
                })
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"

    @staticmethod
    def _holders(gpumem, pdh, adapter):
        """The iGPU's per-process budget and the biggest holders of video memory
        (iGPU and NPU together) and of RAM, for the chat's side panel: why a
        model or the NPU runs out of memory."""
        procs = gpumem.processes()
        snap = gpumem.snapshot(top=6, usage=gpumem._usage(pdh), adapter=adapter,
                               names={pid: n for pid, (n, _) in procs.items()})
        ram = sorted(((ws, n) for n, ws in procs.values() if ws >= 200 << 20), reverse=True)[:6]
        gb = lambda b: round(b / 2**30, 2)                 # noqa: E731
        return {"budget_gb": gb(snap["budget"]), "used_gb": gb(snap["used"]), "npu_gb": gb(snap["npu_used"]),
                "video": [{"name": p["name"], "gb": gb(p["bytes"])} for p in snap["processes"]
                          if p["bytes"] >= 50 << 20],
                "ram": [{"name": n, "gb": gb(ws)} for ws, n in ram]}

    def since(self, seq=0):
        return {"instance": self.instance, "seq": self.seq,
                "interval": self.interval, "ram_total_gb": round(self.ram_total_gb, 1),
                "npu_luid": self.npu_luid, "gpu_luid": self.gpu_luid, "error": self.error,
                "memory": self.memory,
                "samples": [s for s in list(self.samples) if s["seq"] > seq]}


if __name__ == "__main__":
    mon = SystemMonitor()
    time.sleep(3.2)
    d = mon.since()
    print("npu", d["npu_luid"], "gpu", d["gpu_luid"], "error", d["error"])
    for s in d["samples"]:
        print(s)
