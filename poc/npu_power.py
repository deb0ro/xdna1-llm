"""NPU power mode while an NPU engine runs (xrt-smi configure --pmode).

Measured with bench_pmode.py (xrt-smi on Windows does not report the clock):

    mode          1.5B W4 step   30B MoE step   30B MoE prefill
    default       24.97 ms       74.9 ms*       26.0 ms/token
    performance   24.98 ms       71.1 ms        24.0 ms/token
    turbo         24.98 ms       72.2 ms        24.0 ms/token
    balanced      46.41 ms       133.5 ms       39.4 ms/token
    powersaver    56.15 ms       --             --
    (* default varied 70.6 / 79.1 ms between rounds: a dynamic governor that
    clocks down in the host gaps of the 49 dispatches per token)

So "performance" pins the clock: the MoE runs 5-8 % faster and steadily;
"turbo" adds nothing. The mode found at start is restored at process exit.
XDNA_NPU_PMODE selects the mode ("keep" leaves it alone).
"""

import atexit
import os
import re
import subprocess

XRT_SMI = r"C:\Windows\System32\AMD\xrt-smi.exe"
DEFAULT = "performance"
_restore = None


def _run(*args):
    return subprocess.run([XRT_SMI, "--batch", *args], capture_output=True, text=True,
                          encoding="cp1250", errors="replace", timeout=30)


def get_mode():
    m = re.search(r"Power Mode\s*:\s*(\S+)", _run("examine", "-r", "platform").stdout)
    return m.group(1).lower() if m else None


def set_mode(mode):
    _run("configure", "--pmode", mode)
    return get_mode() == mode


def pin():
    """Set the configured mode for this process's NPU work (once) and restore
    the previous one at exit. Never raises: a failure only costs speed."""
    global _restore
    mode = os.environ.get("XDNA_NPU_PMODE", DEFAULT).lower()
    if mode == "keep" or _restore is not None or not os.path.exists(XRT_SMI):
        return
    try:
        before = get_mode()
        if before == mode:
            return
        if set_mode(mode):
            _restore = before
            atexit.register(lambda: set_mode(_restore) if _restore else None)
            print(f"NPU power mode {before} -> {mode} (restored at exit)", flush=True)
    except Exception as e:
        print(f"NPU power mode unchanged ({type(e).__name__}: {e})", flush=True)
