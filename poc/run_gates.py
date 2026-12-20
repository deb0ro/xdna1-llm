"""Regression gates: the CPU-only tests, then the hardware checks, each in its
own process (one NPU user at a time). Exits non-zero if any gate fails.

    python run_gates.py              # CPU tests + NPU/iGPU checks (~10 min, compile cache warm)
    python run_gates.py --cpu        # CPU tests only (no NPU, GPU or model files)
    python run_gates.py --full       # + teacher-forced accuracy vs the FP32 CPU reference (slow, ~16 GB RAM)
    python run_gates.py --chat       # + the long multi-turn chat against a running server.py
    python run_gates.py --moe        # + Qwen3-30B-A3B: dynamic window, accuracy at 2048 and 64
                                     #   (needs ~17 GB free RAM, one engine at a time)

Accuracy thresholds sit a little below the committed results (README): 3B
94.8 % top-1 / mean cos 0.9975, 1.5B 98.0 % / 0.9990 with no hard miss.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

HARDWARE = [
    ["test_hub.py"],
    ["test_dyn_window.py", "qwen2.5-3b-w4"],
    ["test_dyn_window.py", "qwen2.5-1.5b-w4"],
    ["check_prefill_paths.py", "qwen2.5-3b-w4"],
    ["check_prefill_paths.py", "qwen2.5-1.5b-w4"],
    ["check_handoff.py", "qwen2.5-3b-w4"],
    ["check_handoff.py", "qwen2.5-1.5b-w4"],
    ["validate_embed.py", "--chunks", "48"],   # NPU document embeddings vs CPU path
]
ACCURACY = [
    ["validate_q15.py", "--3b", "--context", "2048", "--positions", "96",
     "--min-top1", "0.92", "--min-mean-cos", "0.995"],
    ["validate_q15.py", "--gptq", "--gptq-ref", "--context", "2048", "--positions", "200",
     "--min-top1", "0.96", "--min-mean-cos", "0.998", "--max-hard", "1"],
]
CHAT = [["test_chat_long.py", "qwen2.5-3b-w4-xdna1"]]
# MoE thresholds below the measured 39/39 top-1 and mean cos 0.999
MOE = [
    ["test_moe_window.py"],
    ["validate_moe.py", "--min-top1", "0.95", "--min-mean-cos", "0.995"],
    ["validate_moe.py", "--context", "64", "--min-top1", "0.95", "--min-mean-cos", "0.995"],
    ["validate_moe.py", "--prefill", "--min-top1", "0.95", "--min-mean-cos", "0.995"],
    ["validate_moe_prefill.py"],      # batches, lanes, GPU attention, continuation (vs decode path)
    ["validate_cancel.py"],           # cancelled prefill / decode: stops soon, consistent K/V prefix
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="CPU tests only")
    ap.add_argument("--full", action="store_true", help="also the accuracy validation")
    ap.add_argument("--chat", action="store_true", help="also the long chat (needs server.py)")
    ap.add_argument("--moe", action="store_true", help="also the MoE engine (needs ~17 GB free RAM)")
    args = ap.parse_args()
    runs = [["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]]
    if not args.cpu:
        runs += [[s, *a] for s, *a in HARDWARE]
        runs += ACCURACY if args.full else []
        runs += CHAT if args.chat else []
        if args.moe:
            from qmoe_host import NEEDED_RAM, _free_ram
            if _free_ram() < NEEDED_RAM:
                print(f"MoE gates need {NEEDED_RAM / 2**30:.0f} GB free RAM, "
                      f"{_free_ram() / 2**30:.1f} GB free: close other models first")
                sys.exit(1)
            runs += MOE
    results = []
    for cmd in runs:
        print(f"\n=== {' '.join(cmd)}", flush=True)
        t = time.perf_counter()
        rc = subprocess.run([PY, "-B", *cmd], cwd=HERE).returncode
        results.append((" ".join(cmd), rc, time.perf_counter() - t))
    print("\n=== summary")
    for cmd, rc, dt in results:
        print(f"{'PASS' if rc == 0 else f'FAIL ({rc})':9s} {dt:6.0f} s  {cmd}")
    sys.exit(1 if any(rc for _, rc, _ in results) else 0)


if __name__ == "__main__":
    main()
