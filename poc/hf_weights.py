"""Llama/Qwen2 weights (SmolLM2-135M, Qwen2.5-0.5B) straight from a Hugging Face
safetensors checkpoint.

Exposes the small interface the hawkpoint-npu-llm engine layout expects
(``metadata``, ``bf16_projection(name)``, ``raw(name)``) without that
project's converted package format.
"""

import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from safetensors.numpy import load_file


class HFWeights:
    def __init__(self, model_dir):
        self.root = Path(model_dir)
        config = json.loads((self.root / "config.json").read_text())
        self.config = config
        self.metadata = {
            "hidden_size": config["hidden_size"],
            "intermediate_size": config["intermediate_size"],
            "attention_heads": config["num_attention_heads"],
            "kv_heads": config["num_key_value_heads"],
            "head_dim": config["hidden_size"] // config["num_attention_heads"],
            "layers": config["num_hidden_layers"],
            "vocab_size": config["vocab_size"],
            "rope_theta": float(config.get("rope_theta", 10000.0)),
            "rms_norm_eps": float(config.get("rms_norm_eps", 1e-5)),
            "context_length": 64,
            "model_family": config.get("model_type", "llama"),
        }
        # safetensors.numpy returns bf16 tensors as uint16-like void; load raw
        # and reinterpret so no mantissa bits are lost.
        self._t = {}
        for name, arr in load_file(str(self.root / "model.safetensors")).items():
            if arr.dtype == np.uint16 or arr.dtype.itemsize == 2 and arr.dtype.kind == "V":
                arr = arr.view(bfloat16)
            self._t[name] = arr
        self._derived = {}
        for i in range(self.metadata["layers"]):
            p = f"model.layers.{i}"
            a, m = f"{p}.self_attn", f"{p}.mlp"
            L = f"layer{i:02d}"
            self._derived[f"{L}.qkv"] = np.concatenate(
                [self._t[f"{a}.q_proj.weight"], self._t[f"{a}.k_proj.weight"],
                 self._t[f"{a}.v_proj.weight"]], axis=0)
            self._derived[f"{L}.qkv_bias"] = np.concatenate([
                np.asarray(self._t[f"{a}.{n}_proj.bias"], np.float32)
                if f"{a}.{n}_proj.bias" in self._t
                else np.zeros(self._t[f"{a}.{n}_proj.weight"].shape[0], np.float32)
                for n in ("q", "k", "v")])
            self._derived[f"{L}.o_proj"] = self._t[f"{a}.o_proj.weight"]
            self._derived[f"{L}.gate_up"] = np.concatenate(
                [self._t[f"{m}.gate_proj.weight"], self._t[f"{m}.up_proj.weight"]], axis=0)
            self._derived[f"{L}.down_proj"] = self._t[f"{m}.down_proj.weight"]
            self._derived[f"{L}.input_norm"] = self._t[f"{p}.input_layernorm.weight"]
            self._derived[f"{L}.post_attn_norm"] = self._t[f"{p}.post_attention_layernorm.weight"]
        self._derived["final_norm"] = self._t["model.norm.weight"]
        self._derived["token_embedding"] = self._t["model.embed_tokens.weight"]
        self._derived["lm_head"] = self._t.get("lm_head.weight", self._t["model.embed_tokens.weight"])

    def bf16_projection(self, name):
        return np.asarray(self._derived[name]).astype(bfloat16, copy=False)

    def raw(self, name):
        return self._derived[name]

    def rope_inv_freq(self):
        hd = self.metadata["head_dim"]
        return 1.0 / (self.metadata["rope_theta"] ** (
            np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))
