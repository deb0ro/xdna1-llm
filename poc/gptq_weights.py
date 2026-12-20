"""Qwen2.5 GPTQ-Int4 checkpoints (sym, group 128, no act-order) as W4A8 input.

Exposes the HFWeights interface (metadata, raw, bf16_projection,
rope_inv_freq) with the projections dequantized to FP32, plus
``int4_projection(name)`` -> (signed int4 values [out, in] as int8, FP32
scales [out, in/128]) for packing into the NPU's W4A8 blocks without
re-quantizing.

GPTQ storage: qweight int32 [in/8, out] (eight 4-bit values per word along
the input dimension, lowest nibble first), qzeros int32 [groups, out/8],
scales fp16 [groups, out]; w = scale * (q - zero). ``zero_offset`` is the
constant AutoGPTQ's v1 format adds to the stored zero point (checked against
the unquantized checkpoint by check_zero_offset).
"""

import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from safetensors.numpy import load_file

GROUP = 128


def _unpack_rows(packed):
    """int32 [n, m] -> uint8 [n*8, m], nibble j of word i -> row i*8+j."""
    p = packed.view(np.uint32)
    out = np.empty((p.shape[0], 8, p.shape[1]), np.uint8)
    for j in range(8):
        out[:, j] = (p >> (4 * j)) & 0xF
    return out.reshape(-1, p.shape[1])


def _unpack_cols(packed):
    """int32 [n, m] -> uint8 [n, m*8], nibble j of word k -> column k*8+j."""
    p = packed.view(np.uint32)
    out = np.empty((p.shape[0], p.shape[1], 8), np.uint8)
    for j in range(8):
        out[:, :, j] = (p >> (4 * j)) & 0xF
    return out.reshape(p.shape[0], -1)


class GPTQWeights:
    def __init__(self, model_dir, zero_offset=1):
        self.root = Path(model_dir)
        config = json.loads((self.root / "config.json").read_text())
        qc = config["quantization_config"]
        if not (qc["bits"] == 4 and qc["group_size"] == GROUP and qc["sym"] and not qc["desc_act"]):
            raise ValueError(f"unsupported GPTQ config {qc}")
        self.metadata = {
            "hidden_size": config["hidden_size"],
            "intermediate_size": config["intermediate_size"],
            "attention_heads": config["num_attention_heads"],
            "kv_heads": config["num_key_value_heads"],
            "head_dim": config["hidden_size"] // config["num_attention_heads"],
            "layers": config["num_hidden_layers"],
            "vocab_size": config["vocab_size"],
            "rope_theta": float(config.get("rope_theta", 10000.0)),
            "rms_norm_eps": float(config.get("rms_norm_eps", 1e-6)),
            "context_length": 64,
            "model_family": config.get("model_type", "qwen2"),
        }
        self._t = load_file(str(self.root / "model.safetensors"))
        self.zero_offset = zero_offset
        self._int4 = {}
        self._deq = {}

    # -- GPTQ matrices -------------------------------------------------------
    def _linear(self, prefix):
        """(signed q [out, in] int8, scales [out, groups] FP32) of one nn.Linear."""
        q = _unpack_rows(self._t[f"{prefix}.qweight"]).astype(np.int16)        # [in, out]
        z = _unpack_cols(self._t[f"{prefix}.qzeros"]).astype(np.int16) + self.zero_offset  # [g, out]
        s = self._t[f"{prefix}.scales"].astype(np.float32)                       # [g, out]
        zin = np.repeat(z, GROUP, axis=0)                                         # [in, out]
        signed = (q - zin).T.astype(np.int8)                                      # [out, in]
        return signed, np.ascontiguousarray(s.T)

    def int4_projection(self, name):
        """name like 'layer03.qkv' / '.o_proj' / '.gate_up' / '.down_proj'."""
        if True:  # computed on demand: caching all layers would hold ~1.3 GB
            layer, kind = name.split(".")
            i = int(layer[5:])
            a, m = f"model.layers.{i}.self_attn", f"model.layers.{i}.mlp"
            parts = {"qkv": [f"{a}.q_proj", f"{a}.k_proj", f"{a}.v_proj"], "o_proj": [f"{a}.o_proj"],
                     "gate_up": [f"{m}.gate_proj", f"{m}.up_proj"], "down_proj": [f"{m}.down_proj"]}[kind]
            qs = [self._linear(p) for p in parts]
            return np.concatenate([q for q, _ in qs]), np.concatenate([s for _, s in qs])

    def _dequant(self, name):
        q, s = self.int4_projection(name)
        out, k = q.shape
        return (q.reshape(out, k // GROUP, GROUP) * s[:, :, None]).reshape(out, k).astype(np.float32)

    # -- HFWeights interface ------------------------------------------------------
    def raw(self, name):
        t = self._t
        if name == "token_embedding" or name == "lm_head":
            return t["model.embed_tokens.weight"].astype(np.float32)
        if name == "final_norm":
            return t["model.norm.weight"]
        layer, kind = name.split(".")
        i = int(layer[5:])
        if kind == "input_norm":
            return t[f"model.layers.{i}.input_layernorm.weight"]
        if kind == "post_attn_norm":
            return t[f"model.layers.{i}.post_attention_layernorm.weight"]
        if kind == "qkv_bias":
            a = f"model.layers.{i}.self_attn"
            return np.concatenate([t[f"{a}.{p}_proj.bias"].astype(np.float32) for p in "qkv"])
        return self._dequant(name)

    def bf16_projection(self, name):
        return self._dequant(name).astype(bfloat16)

    def rope_inv_freq(self):
        hd = self.metadata["head_dim"]
        return 1.0 / (self.metadata["rope_theta"] ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))


def check_zero_offset(gptq_dir, ref_dir, name="layer05.gate_up"):
    """Relative error of the dequantized GPTQ weights vs. the BF16 checkpoint
    for zero offsets 0 and 1 -- the right one is a few percent, the wrong one
    is far larger."""
    from hf_weights import HFWeights
    ref = np.asarray(HFWeights(ref_dir).raw(name), np.float32)
    for off in (0, 1):
        g = GPTQWeights(gptq_dir, zero_offset=off)
        d = g.raw(name)
        print(f"zero_offset={off}: rel err {np.linalg.norm(d - ref) / np.linalg.norm(ref):.4f}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "models"
    check_zero_offset(root / "Qwen2.5-1.5B-Instruct-GPTQ-Int4", root / "Qwen2.5-1.5B-Instruct")
