"""Unit test of the online-softmax hub kernels (kernels/q15_hub_online.cc) on
one NPU tile: one KV head of Qwen2.5-3B shapes (8 query heads), one cache
chunk (K and V in the matrix-tile order the host writes), RoPE disabled
(cos = 1, sin = 0), against NumPy attention over the chunk's valid positions
plus the current one. Fails (exit 1) above --max-err or below --min-cos.

    python test_hub.py [--positions 0 1 20 31 32]
"""

import argparse
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.device import Tile, from_name
from aie.iron.kernel import ExternalFunction, Kernel
from aie.utils import config
from aie.utils.hostruntime import set_current_device

from designs import q3w4_layout as ql
from gate import Gate
from designs.kernel_hash import W4_SOURCES, kernel_hash

KERNELS = Path(__file__).resolve().parent / "kernels"
CE = 32 * 128
HPK = 8


@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def hub_test(Inputs: In, Out_: Out, Dump: Out, *, kernels: CompileTime[str] = ""):
    bf16 = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    chunk_ty = np.ndarray[(CE,), bf16]
    vector_ty = np.ndarray[(ql.VECTOR,), bf16]
    lut_ty = np.ndarray[(512,), bf16]
    q_ty = np.ndarray[(2 * 8 * 128,), bf16]
    state_ty = np.ndarray[(32 + 8 * 32 + 8 * 32,), f32]
    acc_ty = np.ndarray[(8 * 128,), f32]
    kv_ty = np.ndarray[(ql.KV_NEW,), bf16]
    inc = [config.cxx_header_path(), str(Path(config.root_path()) / "aie_runtime_lib" / "AIE2"),
           str(KERNELS)]
    init = ExternalFunction("h_init", source_file=str(KERNELS / "q15_hub_online.cc"),
                            arg_types=[chunk_ty, lut_ty, vector_ty], include_dirs=inc,
                            compile_flags=ql.KERNEL_FLAGS + ["-DQH_TEST"])
    o = init.object_file_name
    # the joined vector arrives in a chunk-sized object (first 3072 slots)
    begin = Kernel("h_attn_begin", o, [chunk_ty, lut_ty, q_ty, state_ty, acc_ty, kv_ty, np.int32])
    keys = Kernel("h_attn_keys", o, [chunk_ty, lut_ty, q_ty, state_ty, np.int32])
    values = Kernel("h_attn_values", o, [chunk_ty, lut_ty, state_ty, acc_ty, np.int32])
    end = Kernel("h_attn_end", o, [lut_ty, state_ty, acc_ty, vector_ty, np.int32])
    dump = Kernel("h_dump", o, [state_ty, acc_ty, vector_ty])
    inf = ObjectFifo(chunk_ty, depth=1, name="inp")   # header, joined, K chunk, V chunk
    of = ObjectFifo(vector_ty, depth=1, name="out")
    df = ObjectFifo(vector_ty, depth=1, name="dump")

    def core(ic, op, dp, lut, scratch, q, st, acc, kvn, init, begin, keys, values, end, dump):
        h = ic.acquire(1)
        init(h, lut, scratch)
        ic.release(1)
        j = ic.acquire(1)
        begin(j, lut, q, st, acc, kvn, 0)
        ic.release(1)
        k = ic.acquire(1)
        keys(k, lut, q, st, 0)
        ic.release(1)
        v = ic.acquire(1)
        values(v, lut, st, acc, 0)
        ic.release(1)
        d = dp.acquire(1)
        dump(st, acc, d)
        dp.release(1)
        out = op.acquire(1)
        end(lut, st, acc, out, 0)
        op.release(1)

    worker = Worker(core, [inf.cons(), of.prod(), df.prod(),
                           Buffer(lut_ty, name="lut"), Buffer(vector_ty, name="scr"),
                           Buffer(q_ty, name="q"), Buffer(state_ty, name="st"),
                           Buffer(acc_ty, name="acc"), Buffer(kv_ty, name="kvn"),
                           init, begin, keys, values, end, dump], tile=Tile(0, 2), stack_size=2048)
    ip, oc, dc = inf.prod(tile=Tile(0, 0)), of.cons(tile=Tile(0, 0)), df.cons(tile=Tile(1, 0))

    def seq(inputs, out, dmp, ip, oc, dc):
        tg = TaskGroup()
        ip.fill(inputs, group=tg)
        dc.drain(dmp, wait=True, group=tg)
        oc.drain(out, wait=True, group=tg)
        tg.finish()

    rt = Runtime(seq, [np.ndarray[(4 * CE,), bf16], vector_ty, vector_ty, ip, oc, dc])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()


def tile_k(keys):
    """keys [32 t][128 d] -> K chunk in tile order [16 db][8 tb][8 d][4 t]."""
    kt = keys.T.reshape(16, 8, 8, 4)          # [db][dr][tb][tc]
    return kt.transpose(0, 2, 1, 3).reshape(-1)


def tile_v(vals):
    """values [32 t][128 d] -> V chunk in tile order [4 tb][32 db][8 t][4 d]."""
    return vals.reshape(4, 8, 32, 4).transpose(0, 2, 1, 3).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, nargs="+", default=[0, 1, 20, 31, 32])
    ap.add_argument("--max-err", type=float, default=0.03, help="max abs error (outputs ~N(0, 1/n))")
    ap.add_argument("--min-cos", type=float, default=0.999, help="min cosine per query head")
    ap.add_argument("--dump", action="store_true", help="save the hub state after the values")
    args = ap.parse_args()
    set_current_device(from_name("npu", n_cols=4))
    rng = np.random.default_rng(0)
    q = (rng.standard_normal((HPK, 128)) * 2).astype(bfloat16)
    keys = (rng.standard_normal((33, 128)) * 2).astype(bfloat16)   # 32 cached + current
    vals = rng.standard_normal((33, 128)).astype(bfloat16)
    joined = np.zeros(ql.VECTOR, bfloat16)
    for h in range(HPK):
        base = (h // 4) * ql.SLICE + (h % 4) * 128
        joined[base:base + 128] = q[h]
    joined[4 * ql.SLICE:4 * ql.SLICE + 128] = keys[32]
    joined[5 * ql.SLICE:5 * ql.SLICE + 128] = vals[32]
    gate = Gate("test_hub")
    khash = kernel_hash(*W4_SOURCES, extra=" ".join(ql.KERNEL_FLAGS) + " test")
    for p in args.positions:
        header = np.zeros(CE, bfloat16)
        header[0:64] = bfloat16(1.0)                  # cos hi = 1, others 0: no rotation
        header.view(np.uint16)[ql.HEADER_POSITION] = p
        n = min(p, 32)
        kc = tile_k(np.asarray(keys[:32]))
        vc = tile_v(np.asarray(vals[:32]))
        jc = np.zeros(CE, bfloat16)
        jc[:ql.VECTOR] = joined
        inputs = np.concatenate([header, jc, kc, vc])
        out = iron.zeros(ql.VECTOR, dtype=bfloat16, device="npu")
        dmp = iron.zeros(ql.VECTOR, dtype=bfloat16, device="npu")
        hub_test(iron.tensor(inputs, dtype=bfloat16, device="npu"), out, dmp, kernels=khash)
        if args.dump:
            d = dmp.numpy().view(np.float32)
            np.save(f"hub_dump_{p}.npy", d)
        got = out.numpy().astype(np.float32)[:HPK * 128].reshape(HPK, 128)
        K = np.concatenate([keys[:n], keys[32:33]]).astype(np.float32)
        V = np.concatenate([vals[:n], vals[32:33]]).astype(np.float32)
        s = q.astype(np.float32) @ K.T / np.sqrt(128)
        w = np.exp(s - s.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        want = w @ V
        err = np.abs(got - want).max()
        cos = [float(g @ r / np.linalg.norm(g) / np.linalg.norm(r)) for g, r in zip(got, want)]
        gate.check(f"position {p:2d}", err <= args.max_err and min(cos) >= args.min_cos,
                   f"max abs err {err:.4f}, min cos {min(cos):.5f}")
    gate.done()


if __name__ == "__main__":
    main()
