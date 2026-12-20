"""Qwen3-MoE GPTQ-Int4 checkpoints (Qwen/Qwen3-30B-A3B-GPTQ-Int4), read lazily.

The 16.9 GB safetensors file is memory-mapped (safe_open), never loaded as a
whole: tensors are read when asked for. GPTQ storage and zero offset as in
gptq_weights.py (sym, group 128, no act-order): w = scale * (q - (zero + 1)).

Per layer: attention q/k/v/o (GPTQ; q 4096 = 32 heads x 128, k/v 512 = 4 KV
heads), q_norm/k_norm (RMSNorm over each head's 128 dims, shared by the heads),
the router ``mlp.gate`` (FP16 [128 experts, 2048]) and 128 experts with
gate/up [768, 2048] and down [2048, 768] (GPTQ).
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from gptq_weights import GROUP, _unpack_cols, _unpack_rows


class MoEWeights:
    def __init__(self, model_dir, zero_offset=1):
        self.root = Path(model_dir)
        c = json.loads((self.root / "config.json").read_text())
        qc = c["quantization_config"]
        if not (qc["bits"] == 4 and qc["group_size"] == GROUP and qc["sym"] and not qc["desc_act"]):
            raise ValueError(f"unsupported GPTQ config {qc}")
        if c.get("model_type") != "qwen3_moe" or c.get("mlp_only_layers") or c.get("decoder_sparse_step", 1) != 1:
            raise ValueError("expected a Qwen3-MoE model with MoE in every layer")
        self.metadata = {
            "hidden_size": c["hidden_size"], "attention_heads": c["num_attention_heads"],
            "kv_heads": c["num_key_value_heads"], "head_dim": c["head_dim"],
            "layers": c["num_hidden_layers"], "vocab_size": c["vocab_size"],
            "experts": c["num_experts"], "experts_per_token": c["num_experts_per_tok"],
            "moe_intermediate_size": c["moe_intermediate_size"],
            "norm_topk_prob": bool(c["norm_topk_prob"]),
            "rope_theta": float(c["rope_theta"]), "rms_norm_eps": float(c["rms_norm_eps"]),
            "tie_word_embeddings": bool(c.get("tie_word_embeddings", False)),
            "model_family": "qwen3_moe",
        }
        self._f = safe_open(str(self.root / "model.safetensors"), framework="numpy")
        self.zero_offset = zero_offset

    def tensor(self, name):
        return self._f.get_tensor(name)

    # -- GPTQ matrices -----------------------------------------------------------------
    def linear(self, prefix):
        """(signed int4 values [out, in] as int8, FP32 scales [out, in/128])."""
        q = _unpack_rows(self.tensor(f"{prefix}.qweight")).astype(np.int16)         # [in, out]
        z = _unpack_cols(self.tensor(f"{prefix}.qzeros")).astype(np.int16) + self.zero_offset
        s = self.tensor(f"{prefix}.scales").astype(np.float32)                        # [g, out]
        signed = (q - np.repeat(z, GROUP, axis=0)).T.astype(np.int8)                  # [out, in]
        return signed, np.ascontiguousarray(s.T)

    def dequant(self, prefix, dtype=np.float32):
        q, s = self.linear(prefix)
        out, k = q.shape
        return (q.reshape(out, k // GROUP, GROUP) * s[:, :, None]).reshape(out, k).astype(dtype)

    def dequant_t(self, prefix, dtype=np.float32):
        """Dequantized weights transposed, [in, out] (y = x @ W): no transpose
        or repeat of the GPTQ layout, ~5x faster than dequant()."""
        q = _unpack_rows(self.tensor(f"{prefix}.qweight"))                        # [in, out] uint8
        z = _unpack_cols(self.tensor(f"{prefix}.qzeros")).astype(np.float32) + self.zero_offset
        s = self.tensor(f"{prefix}.scales").astype(np.float32)                       # [g, out]
        k, n = q.shape
        w = (q.reshape(k // GROUP, GROUP, n).astype(np.float32) - z[:, None, :]) * s[:, None, :]
        return w.reshape(k, n).astype(dtype, copy=False)

    @staticmethod
    def attn(layer, proj):
        return f"model.layers.{layer}.self_attn.{proj}_proj"

    @staticmethod
    def expert(layer, e, proj):
        return f"model.layers.{layer}.mlp.experts.{e}.{proj}_proj"

    # -- small tensors -------------------------------------------------------------------
    def router(self, layer):
        return self.tensor(f"model.layers.{layer}.mlp.gate.weight").astype(np.float32)   # [E, H]

    def norm(self, layer, kind):
        """kind: input / post / q / k (FP32)."""
        name = {"input": "input_layernorm", "post": "post_attention_layernorm",
                "q": "self_attn.q_norm", "k": "self_attn.k_norm"}[kind]
        return self.tensor(f"model.layers.{layer}.{name}.weight").astype(np.float32)

    def final_norm(self):
        return self.tensor("model.norm.weight").astype(np.float32)

    def embedding(self):
        return self.tensor("model.embed_tokens.weight")         # FP16 [V, H]

    def lm_head(self):
        return self.tensor("lm_head.weight")                    # FP16 [V, H]

    def raw(self, name):
        """The HFWeights names smol.py uses."""
        if name == "token_embedding":
            return self.embedding()
        if name == "lm_head":
            return self.lm_head()
        if name == "final_norm":
            return self.final_norm()
        raise KeyError(name)

    def rope_inv_freq(self):
        hd = self.metadata["head_dim"]
        return 1.0 / (self.metadata["rope_theta"] ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))

    def check_zero_offset(self, layer=0):
        """Symmetric GPTQ: with the right offset every signed value is in [-8, 7]
        and the zero point is 8 -- returns (min, max) of the signed values."""
        q, _ = self.linear(self.attn(layer, "q"))
        return int(q.min()), int(q.max())
