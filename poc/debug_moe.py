"""Dispatch-level check of the NPU MoE engine against the planned arithmetic
(sim_moe.py) on the CPU, at position 0:

    dispatch 0  attention of layer 0: new K and V of the four KV heads, hidden
    dispatch 1  experts of layer 0 (the host router's picks) + attention of 1

    python debug_moe.py [--dispatches 2]
"""

import argparse

import numpy as np

from moe_ref import MODEL, rmsnorm, rope, route
from moe_weights import MoEWeights
from sim_moe import SimMoE, bf


def cos(a, b):
    a, b = np.ravel(np.asarray(a, np.float32)), np.ravel(np.asarray(b, np.float32))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dispatches", type=int, default=2)
    ap.add_argument("--token", type=int, default=151644)       # <|im_start|>
    args = ap.parse_args()
    w = MoEWeights(MODEL)
    sim = SimMoE(w)
    from qmoe_host import QMoEEngine
    eng = QMoEEngine(w, chunks=2)
    H, KV, D = sim.H, sim.KV, sim.D
    x = bf(sim.embedding[args.token])
    eng.set_position(0)
    routes = np.zeros(48, np.float32)
    picked = None
    for d in range(args.dispatches):
        h_npu, new = eng.dispatch(d, x.astype(np.float32), routes, picked, 0)
        h_npu = np.asarray(h_npu, np.float32)
        # CPU: experts of layer d-1, then attention of layer d (position 0: RoPE is identity)
        if d > 0:
            hp = bf(rmsnorm(x, sim.norms[d - 1]["post"], sim.eps))
            x = bf(x + sim.moe_npu(d - 1, hp, picked, wts))
            print(f"  after experts of layer {d - 1}: |x| {np.linalg.norm(x):.3f}")
        a, n = sim.attn(d), sim.norms[d]
        hin = bf(rmsnorm(x, n["input"], sim.eps))
        q = sim.gemv(a["q"], hin).reshape(H, D)
        k = sim.gemv(a["k"], hin).reshape(KV, D)
        v = sim.gemv(a["v"], hin).reshape(KV, D)
        k = bf(rmsnorm(k, n["k"], sim.eps))
        att = np.stack([v[hh // (H // KV)] for hh in range(H)])
        x = bf(x + sim.gemv(a["o"], bf(att.reshape(-1))))
        print(f"dispatch {d}: K cos {[round(cos(new[i, 0], k[i]), 4) for i in range(KV)]}")
        print(f"            V cos {[round(cos(new[i, 1], v[i]), 4) for i in range(KV)]}")
        print(f"            hidden cos {cos(h_npu, x):.5f} |npu| {np.linalg.norm(h_npu):.3f} |cpu| {np.linalg.norm(x):.3f}")
        picked, wts = route(sim.routers[d], bf(rmsnorm(x, sim.norms[d]["post"], sim.eps)), 8)
        routes = np.repeat(wts, 6)
        x = h_npu if False else x           # continue from the CPU state
        x_for_npu = x
    eng.close()


if __name__ == "__main__":
    main()
