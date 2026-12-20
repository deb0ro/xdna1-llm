"""FP32 NumPy reference decoder for SmolLM2 (Llama architecture).

Used two ways: as the numerical reference the NPU engine is checked against,
and as the CPU-only baseline for speed comparisons.
"""

import numpy as np
from ml_dtypes import bfloat16


def _bf(a):
    return np.asarray(a, np.float32).astype(bfloat16).astype(np.float32)


def _id(a):
    return a


def rmsnorm(x, gamma, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gamma


def rope(x, cos, sin):
    # HF Llama "rotate_half" convention on the last axis (head_dim).
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


class CPUDecoder:
    def __init__(self, w, context=2048, bf16=False):
        """bf16=True rounds activations to BF16 where the NPU kernels do."""
        md = w.metadata
        self.r = _bf if bf16 else _id
        self.md = md
        self.eps = md["rms_norm_eps"]
        self.H, self.KV, self.D = md["attention_heads"], md["kv_heads"], md["head_dim"]
        self.hidden = md["hidden_size"]
        self.inv_freq = w.rope_inv_freq()
        f = lambda n: np.asarray(w.raw(n), dtype=np.float32)
        self.layers = []
        for i in range(md["layers"]):
            L = f"layer{i:02d}"
            self.layers.append(dict(
                qkv=f(f"{L}.qkv"), bias=f(f"{L}.qkv_bias"), o=f(f"{L}.o_proj"), gate_up=f(f"{L}.gate_up"),
                down=f(f"{L}.down_proj"), n1=f(f"{L}.input_norm"), n2=f(f"{L}.post_attn_norm")))
        self.final_norm = f("final_norm")
        self.embedding = f("token_embedding")
        self.lm_head = f("lm_head")
        self.context = context
        self.k = np.zeros((md["layers"], self.KV, context, self.D), np.float32)
        self.v = np.zeros_like(self.k)

    def reset(self):
        self.k[:] = 0
        self.v[:] = 0

    def hidden_step(self, token, pos):
        """All decoder layers + final norm for one token; returns normed hidden."""
        H, KV, D = self.H, self.KV, self.D
        x = self.embedding[token].copy()
        ang = np.float32(pos) * self.inv_freq
        cos, sin = np.cos(ang), np.sin(ang)
        inter = self.md["intermediate_size"]
        r = self.r
        x = r(x)

        def norm(v, g):
            inv = 1.0 / np.sqrt(np.mean(v * v) + self.eps)
            return r(r(v * r(inv)) * g)

        for li, l in enumerate(self.layers):
            h = norm(x, l["n1"])
            qkv = r(l["qkv"] @ h + l["bias"])
            q = qkv[:H * D].reshape(H, D)
            k = qkv[H * D:(H + KV) * D].reshape(KV, D)
            v = qkv[(H + KV) * D:].reshape(KV, D)
            q, k = r(rope(q, cos, sin)), r(rope(k, cos, sin))
            self.k[li, :, pos], self.v[li, :, pos] = k, v
            keys, vals = self.k[li, :, :pos + 1], self.v[li, :, :pos + 1]
            qg = q.reshape(KV, H // KV, D)
            s = np.einsum("gqd,gtd->gqt", qg, keys) / np.sqrt(D)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            att = r(np.einsum("gqt,gtd->gqd", s, vals).reshape(H * D))
            x = r(x + r(l["o"] @ att))
            h = norm(x, l["n2"])
            gu = r(l["gate_up"] @ h)
            g, u = gu[:inter], gu[inter:]
            x = r(x + r(l["down"] @ r(r(g / (1 + np.exp(-g))) * u)))
        return rmsnorm(x, self.final_norm, self.eps)

    def logits(self, normed):
        return self.lm_head @ np.asarray(normed, np.float32)
