"""NPU decoder step time under the XRT power modes (xrt-smi configure --pmode).

xrt-smi on Windows does not report the NPU clock, so the effect of a mode is
measured: per mode the median time of one NPU decoder step (no LM head, no
sampling) over --positions positions, in one process (the engine is built
once; the mode is switched between rounds). The mode is set back to the one
found at the start, also on an error.

    python bench_pmode.py [--model qwen2.5-1.5b-w4] [--modes default,performance,turbo]
"""

import argparse
import re
import subprocess
import time

import numpy as np

XRT_SMI = r"C:\Windows\System32\AMD\xrt-smi.exe"
MODES = ("default", "powersaver", "balanced", "performance", "turbo")


def get_mode():
    out = subprocess.run([XRT_SMI, "--batch", "examine", "-r", "platform"], capture_output=True, text=True, encoding="cp1250", errors="replace").stdout
    m = re.search(r"Power Mode\s*:\s*(\S+)", out)
    return m.group(1).lower() if m else None


def set_mode(mode):
    out = subprocess.run([XRT_SMI, "--batch", "configure", "--pmode", mode], capture_output=True, text=True, encoding="cp1250", errors="replace")
    if get_mode() != mode:
        raise RuntimeError(f"could not set power mode {mode}: {out.stdout} {out.stderr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b-w4")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=2, help="passes over all modes (order alternates)")
    ap.add_argument("--prefill", type=int, default=0,
                    help="MoE: also time a batched NPU prefill of this many tokens per mode")
    a = ap.parse_args()
    modes = a.modes.split(",")
    original = get_mode()
    print(f"power mode at start: {original}", flush=True)
    from smol import SmolLM
    llm = SmolLM("npu+cpu", model=a.model)
    eng = llm.npu
    rng = np.random.default_rng(0)
    toks = rng.integers(100, 20000, max(a.positions, a.prefill))
    res = {m: [] for m in modes}
    pf = {m: [] for m in modes}
    try:
        for r in range(a.rounds):
            for mode in (modes if r % 2 == 0 else modes[::-1]):
                set_mode(mode)
                time.sleep(1)
                eng.reset()
                eng.step(llm.emb[int(toks[0])], 0)          # warm
                ts = []
                for pos in range(a.positions):
                    t = time.perf_counter()
                    eng.step(llm.emb[int(toks[pos])], pos)
                    ts.append(time.perf_counter() - t)
                res[mode].append(float(np.median(ts)) * 1e3)
                msg = f"round {r}, {mode:11s}: median step {res[mode][-1]:.2f} ms"
                if a.prefill:
                    eng.reset()
                    x = llm.emb[toks[:a.prefill]].astype(np.float32)
                    t = time.perf_counter()
                    eng.prefill(x, 0)
                    pf[mode].append((time.perf_counter() - t) / a.prefill * 1e3)
                    msg += f", prefill {pf[mode][-1]:.1f} ms/token"
                print(msg, flush=True)
    finally:
        set_mode(original)
        print(f"power mode restored: {get_mode()}", flush=True)
    base = np.mean(res[modes[0]])
    print(f"\n{a.model}, NPU decoder step, median over {a.positions} positions, mean of {a.rounds} rounds:")
    for m in modes:
        v = np.mean(res[m])
        print(f"  {m:11s} {v:7.2f} ms  ({base / v:.2f}x vs {modes[0]})")
        if pf[m]:
            print(f"  {'':11s} prefill {np.mean(pf[m]):6.2f} ms/token ({np.mean(pf[modes[0]]) / np.mean(pf[m]):.2f}x)")


if __name__ == "__main__":
    main()
