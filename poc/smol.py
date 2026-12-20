"""LLM generation across NPU, iGPU and CPU.

Models (``model``; context windows in NPU_CONTEXT, checked by check_context):

  qwen2.5-1.5b-w4  (default) official GPTQ-Int4 weights, W4A8 NPU engine with two
                   attention hubs and a dynamic K/V window, context 32..2048
  qwen2.5-3b-w4    the same for Qwen2.5-3B (seven weight streams), context 32..2048
  smollm2-135m  NPU engine with chunked K/V streaming, context 64..1024
                (``context=64`` selects the original single-chunk engine)
  qwen2.5-1.5b  NPU engine for the 1.5B shapes (designs/q15_engine.py), context
                32..512 (32-position chunks), LM head on the iGPU (or CPU)
  qwen2.5-0.5b  NPU engine with chunked K/V streaming, context 64..512
                (``context=64`` selects the original engine); the 151,936-row
                LM head runs on the iGPU with npu+gpu, on the NPU otherwise

Placements (``placement``):

  npu+gpu  decoder on the XDNA1 NPU; prompt prefill on the Radeon iGPU
           (DirectML) with the K/V handed to the NPU; LM head + argmax on the
           iGPU; tokenizer/sampling/orchestration on the CPU
  npu+cpu  decoder on the NPU, everything else on the CPU
  cpu      everything on the CPU (FP32 NumPy reference, for comparison)

Prompts longer than the window are fitted at turn boundaries (``fit_prompt``).
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

import chat_template
from hf_weights import HFWeights

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache"
PLACEMENTS = ("npu+gpu", "npu+cpu", "cpu")
GPU_PREFILL_MIN = 4  # new prompt tokens from which the iGPU prefill beats the NPU
NPU_PREFILL_MIN = 8  # new prompt tokens from which the MoE engine's batched NPU prefill pays off
MODELS = {
    "smollm2-135m": dict(dir="SmolLM2-135M-Instruct", context=1024,
                         system=chat_template.DEFAULT_SYSTEM),
    # prefill_p_buckets: every GPU prefill session holds its own copy of the
    # weights (Qwen: ~0.7 GB), so Qwen uses a single past bucket.
    "qwen2.5-0.5b": dict(dir="Qwen2.5-0.5B-Instruct", context=512, prefill_p_buckets=(512,),
                         system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),
    # 1.5B: one GPU prefill session only (its FP16 weights are ~2.9 GB), so
    # prompts are prefilled in 64-token segments against a 512-token past.
    # W4A8 on the NPU from Qwen's official GPTQ-Int4 checkpoint (683 MB per token
    # instead of 2.64 GB); the GPU prefill uses the same weights, dequantized.
    "qwen2.5-1.5b-w4": dict(dir="Qwen2.5-1.5B-Instruct-GPTQ-Int4", gptq=True,
                            tokenizer_dir="Qwen2.5-1.5B-Instruct", context=2048,
                            prefill_p_buckets=(2048,), prefill_t_buckets=(64, 256),
                            system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),
    "qwen2.5-3b-w4": dict(dir="Qwen2.5-3B-Instruct-GPTQ-Int4", gptq=True, context=2048,
                          prefill_p_buckets=(2048,), prefill_t_buckets=(64, 256), prefill_int4=True,
                          # int4 sessions are small (1.6 GB): an extra short-past one for TTFT
                          prefill_sessions=((64, 256), (64, 2048), (256, 2048)),
                          system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),
    # MoE, 30.5B parameters (3.3B active): one NPU dispatch per layer with the
    # router on the CPU (qmoe_host.py). Its ~15.4 GB of weights leave no room
    # for a GPU prefill, so prompts are prefilled on the NPU token by token.
    "qwen3-30b-a3b": dict(dir="Qwen3-30B-A3B-GPTQ-Int4", moe=True, context=2048, system=None,
                          think=False),
    "qwen2.5-1.5b": dict(dir="Qwen2.5-1.5B-Instruct", context=512, prefill_p_buckets=(512,),
                         prefill_t_buckets=(64,),
                         system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),
}
DEFAULT_MODEL = "qwen2.5-1.5b-w4"

# NPU context windows: (positions per cache chunk, largest window); a window is
# chunk x a power of two. 64 also selects the original single-chunk engines of
# SmolLM and Qwen2.5-0.5B.
NPU_CONTEXT = {"smollm2-135m": (64, 1024), "qwen2.5-0.5b": (64, 512), "qwen2.5-1.5b": (32, 512),
               "qwen2.5-1.5b-w4": (32, 2048), "qwen2.5-3b-w4": (32, 2048), "qwen3-30b-a3b": (32, 2048)}
CPU_MAX_CONTEXT = 8192


def supported(model, placement):
    """False for combinations that cannot run (the MoE model has no CPU decoder)."""
    return not (MODELS[model].get("moe") and placement == "cpu")


def check_context(model, placement, context):
    """The context window ``model`` gets on ``placement`` (``None``: the
    model's default); ValueError, before anything is loaded, if the model,
    placement or context is unsupported."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {tuple(MODELS)}")
    if not supported(model, placement):
        raise ValueError(f"{model} runs on the NPU only (placement npu+gpu or npu+cpu)")
    if context is None:
        return MODELS[model]["context"] if placement != "cpu" else 2048
    if isinstance(context, bool) or not isinstance(context, int) or context < 1:
        raise ValueError(f"context must be a positive integer, got {context!r}")
    if placement == "cpu":
        if context > CPU_MAX_CONTEXT:
            raise ValueError(f"context on the CPU is at most {CPU_MAX_CONTEXT}")
        return context
    chunk, limit = NPU_CONTEXT[model]
    n = context // chunk
    if context % chunk or n & (n - 1) or context > limit:
        sizes = ", ".join(str(chunk << i) for i in range((limit // chunk).bit_length()))
        raise ValueError(f"context of {model} on the NPU must be one of {sizes}")
    return context


class PromptError(ValueError):
    """The prompt cannot be generated from (e.g. it tokenizes to nothing)."""


@dataclass
class Stats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    new_tokens: int = 0
    ttft: float = 0.0
    decode_time: float = 0.0
    finish_reason: str = "length"  # "stop" (EOS or on_text asked to stop) or "length"
    dropped_messages: int = 0      # oldest turns left out to fit the context
    prompt_truncated: bool = False  # system prompt dropped or last message cut
    # wall time per phase (sequential phases: their sum is the generation time);
    # a phase name says which devices it uses, e.g. moe_prefill = NPU + CPU (+ GPU)
    phases: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)   # calls per phase (e.g. decoder steps)
    # breakdown of a hybrid phase, e.g. moe_prefill: time the host waited for the
    # NPU, iGPU attention time, dispatches (overlapping: not a split of the wall time)
    detail: dict = field(default_factory=dict)

    def add(self, name, dt):
        self.phases[name] = self.phases.get(name, 0.0) + dt
        self.counts[name] = self.counts.get(name, 0) + 1

    @property
    def tok_s(self):
        return (self.new_tokens - 1) / self.decode_time if self.new_tokens > 1 and self.decode_time else 0.0


class SmolLM:
    npu = None   # the NPU engine (None on the CPU placement)
    cpu = None   # the NumPy reference decoder (CPU placement only)

    def __init__(self, placement="npu+gpu", model=DEFAULT_MODEL, context=None, gpu_prefill=True):
        if placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}")
        if model not in MODELS:
            raise ValueError(f"model must be one of {tuple(MODELS)}")
        spec = MODELS[model]
        context = check_context(model, placement, context)
        self.model, self.placement, self.system = model, placement, spec["system"]
        self.think = spec.get("think", True)
        model_dir = ROOT / "models" / spec["dir"]
        if spec.get("moe"):
            from moe_weights import MoEWeights
            self.w = MoEWeights(model_dir)
        elif spec.get("gptq"):
            from gptq_weights import GPTQWeights
            self.w = GPTQWeights(model_dir)
        else:
            self.w = HFWeights(model_dir)
        tok_dir = ROOT / "models" / spec.get("tokenizer_dir", spec["dir"])
        self.tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        self.eos = {self.tok.token_to_id("<|im_end|>"), self.tok.token_to_id("<|endoftext|>")}
        self.npu_head = False  # NPU returns logits itself (Qwen engine)
        self._lm_head = None
        if placement == "cpu":
            from cpu_ref import CPUDecoder
            self.context = context
            self.cpu = CPUDecoder(self.w, context=self.context)
        else:
            import npu_power
            npu_power.pin()   # "performance": the MoE 5-8 % faster and steady (bench_pmode.py)
            hidden = self.w.metadata["hidden_size"]
            if model == "qwen2.5-0.5b" and context == 64:
                from npu_engine import QwenNPUEngine
                self.npu = QwenNPUEngine(self.w)
                self.npu_head = True
                self.npu.step(np.zeros(hidden, bfloat16), 0, logits=False)  # compile/load
                self.npu.step(np.zeros(hidden, bfloat16), 0, logits=True)
            elif spec.get("moe"):
                from qmoe_host import QMoEEngine
                self.npu = QMoEEngine(self.w, max_context=context, verbose=False,
                                      gpu=placement == "npu+gpu")
                self.npu.prefill(np.zeros((2, hidden), np.float32), 0)   # build the prefill designs
            elif model in ("qwen2.5-1.5b-w4", "qwen2.5-3b-w4"):
                from npu_engine import Qwen15Engine
                self.npu = Qwen15Engine(self.w, max_context=context, w4=True)
                self.npu.warmup()
            elif model == "qwen2.5-1.5b":
                from npu_engine import Qwen15Engine
                self.npu = Qwen15Engine(self.w, max_context=context)
                self.npu.warmup()
            elif model == "qwen2.5-0.5b":
                # With the iGPU available the NPU stops at the final RMSNorm and
                # the LM head runs on the GPU (3.7 ms vs 7.5 ms on the NPU); the
                # CPU (9.4 ms) would be slower than the NPU, so npu+cpu keeps it.
                from npu_engine import QwenLongEngine
                self.npu_head = placement != "npu+gpu"
                self.npu = QwenLongEngine(self.w, max_context=context,
                                          npu_head=self.npu_head)
                self.npu.warmup()
            elif context == 64:
                from npu_engine import NPUDecoderEngine
                self.npu = NPUDecoderEngine(self.w)
            else:
                from npu_engine import NPULongEngine
                self.npu = NPULongEngine(self.w, max_context=context)
                self.npu.warmup()  # compile/load every chunk-count bucket up front
            self.npu.reset()
            self.context = self.npu.context
            self.emb = np.asarray(self.w.raw("token_embedding")).astype(bfloat16)
        self.gpu = None  # GPU LM head (models whose NPU engine returns the hidden state)
        self.prefill = None
        if placement == "npu+gpu":
            if not self.npu_head:
                import cache_id
                from gpu_head import GPUHead, TwoStageHead
                ident = cache_id.checkpoint_id(self.w.root)
                if self.w.metadata["hidden_size"] % 128 == 0:  # Qwen: int4 + exact rescoring
                    self.gpu = TwoStageHead(self.lm_head, CACHE_DIR / model, ident=ident)
                else:                                          # SmolLM (576): FP16 head
                    self.gpu = GPUHead(self.lm_head, CACHE_DIR / model, ident=ident)
                if self.gpu.provider != "DmlExecutionProvider":
                    raise RuntimeError("DirectML provider unavailable; use --placement npu+cpu")
            if gpu_prefill and hasattr(self.npu, "write_kv"):
                from gpu_prefill import GPUPrefill
                p_buckets = spec.get("prefill_p_buckets")
                self.prefill = GPUPrefill(
                    self.w, CACHE_DIR, max_context=self.context,
                    p_buckets=tuple(min(b, self.context) for b in p_buckets) if p_buckets else None,
                    t_buckets=spec.get("prefill_t_buckets"), int4=spec.get("prefill_int4", False),
                    sessions=spec.get("prefill_sessions"))
        self._cached = []  # token ids whose K/V are valid at positions 0..n-1
        if placement == "npu+gpu":
            # Everything has been packed into the NPU buffer and the GPU
            # sessions; the host copies of the checkpoint (3 GB for 1.5B, plus
            # the FP32 LM head used to build the GPU head) are no longer needed.
            self.w = None
            self._lm_head = None
            import gc
            gc.collect()

    @property
    def devices(self):
        """Devices this instance actually uses per stage (for telemetry)."""
        if self.placement == "cpu":
            return {"prefill": "cpu", "decoder": "cpu", "lm_head": "cpu"}
        head = "npu" if self.npu_head else ("gpu" if self.gpu is not None else "cpu")
        if self.prefill is not None:
            prefill = "gpu"
        elif hasattr(self.npu, "prefill"):
            gpu = getattr(getattr(self.npu, "_prefill", None), "gpu_attn", None) is not None
            prefill = "npu+cpu+gpu" if gpu else "npu+cpu"
        else:
            prefill = "npu"
        return {"prefill": prefill, "decoder": "npu", "lm_head": head}

    @property
    def broken(self):
        """True once the NPU engine is in an unknown state (reload the model)."""
        return bool(getattr(self.npu, "broken", False))

    @property
    def lm_head(self):
        if self._lm_head is None:
            self._lm_head = np.ascontiguousarray(np.asarray(self.w.raw("lm_head"), np.float32))
        return self._lm_head

    # -- devices ---------------------------------------------------------------
    def _prefill_token(self, token, pos, stats):
        """Run one prompt position whose output is not needed."""
        t = time.perf_counter()
        if self.placement == "cpu":
            self.cpu.hidden_step(token, pos)
            stats.add("cpu_decoder", time.perf_counter() - t)
        else:
            self.npu.step(self.emb[token], pos, **({"logits": False} if self.npu_head else {}))
            stats.add("npu_decoder", time.perf_counter() - t)

    def _decode(self, token, pos, stats, need_full):
        """One position -> logits, or the token id on the GPU greedy path."""
        t = time.perf_counter()
        if self.placement == "cpu":
            h = self.cpu.hidden_step(token, pos)
            stats.add("cpu_decoder", time.perf_counter() - t)
        elif self.npu_head:
            logits = self.npu.step(self.emb[token], pos, logits=True)
            stats.add("npu_decoder+lm_head", time.perf_counter() - t)
            return logits
        else:
            h = np.asarray(self.npu.step(self.emb[token], pos), np.float32)
            stats.add("npu_decoder", time.perf_counter() - t)
        return self._logits(h, stats, need_full)

    def _logits(self, h, stats, need_full):
        t = time.perf_counter()
        if self.gpu is not None:
            out = self.gpu.logits(h) if need_full else self.gpu.argmax(h)
            stats.add("gpu_lm_head", time.perf_counter() - t)
        else:
            out = self.lm_head @ h
            stats.add("cpu_lm_head", time.perf_counter() - t)
        return out

    # -- prompt handling -------------------------------------------------------
    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def fit_prompt(self, messages, min_new):
        """Render messages into at most context-min_new tokens: drop oldest turns
        first, then the system prompt, then the oldest part of the last message.

        Dropping turns changes the start of the prompt and so invalidates the
        whole prefix cache (a full re-prefill). To make that rare, turns are
        dropped in one block down to a quarter of the context below the budget,
        starting the kept part at a user message, and the same cut is reused in
        later calls of the conversation for as long as it still fits."""
        budget = self.context - min_new
        msgs = list(messages)
        system = None
        if msgs and msgs[0]["role"] == "system":
            system = msgs.pop(0)
        head = [system] if system else []
        render = lambda k: self.encode(chat_template.render(head + msgs[k:], system=self.system,
                                                           think=self.think))
        cut = 0
        anchor = getattr(self, "_cut", None)
        if anchor and anchor[0] < len(msgs) and msgs[anchor[0]] == anchor[1]:
            cut = anchor[0]  # same conversation: keep its earlier cut
        ids = render(cut)
        if len(ids) > budget:
            target = budget - self.context // 4
            while cut < len(msgs) - 1 and (len(ids) > target or msgs[cut]["role"] != "user"):
                cut += 1
                ids = render(cut)
        self._cut = (cut, msgs[cut]) if cut else None
        msgs = msgs[cut:]
        self._trim = [cut, False]  # (dropped messages, truncated) for the caller's stats
        if len(ids) > budget:  # drop the default system prompt too
            self._trim[1] = True
            ids = self.encode(chat_template.render(
                [{"role": "system", "content": ""}] + msgs, think=self.think))
        if len(ids) > budget:  # keep the tail of the final message
            tail = self.encode("<|im_start|>assistant\n")
            ids = ids[:4] + ids[-(budget - 4):] if budget > len(tail) + 4 else ids[-budget:]
        return ids

    # -- generation ------------------------------------------------------------
    def generate(self, messages, max_new=64, temperature=0.0, top_p=0.9,
                 repetition_penalty=1.1, seed=None, on_text=None, cancel=None):
        """cancel: a cancel.CancelToken, checked before each prompt token
        prefilled one by one, between the MoE prefill's NPU dispatches and
        before each decoded token (raises cancel.Cancelled). However the call
        ends, the prefix cache keeps exactly the positions whose K/V were
        computed."""
        stats = Stats()
        min_new = min(max_new, self.context // 4)
        if isinstance(messages, str):  # raw completion prompt, no chat template
            ids = self.encode(messages)[-(self.context - min_new):]
        else:
            ids = self.fit_prompt(messages, min_new)
            stats.dropped_messages, stats.prompt_truncated = self._trim
        if not ids:
            raise PromptError("the prompt is empty (no tokens)")
        max_new = min(max_new, self.context - len(ids))
        stats.prompt_tokens = len(ids)

        # Prefix reuse: K/V for a shared token prefix is still valid.
        start = 0
        while start < min(len(self._cached), len(ids) - 1) and self._cached[start] == ids[start]:
            start += 1
        if self.placement == "cpu" and start == 0:
            self.cpu.reset()
        stats.cached_tokens = start
        # From here on positions >= start get overwritten. _valid counts the
        # positions of seq whose K/V are computed: all the prefix cache keeps
        # when the call is interrupted (cancelled, client gone, an error).
        seq = list(ids)
        self._cached, self._valid = ids[:start], start
        try:
            return self._generate(ids, seq, start, stats, max_new, temperature, top_p,
                                  repetition_penalty, seed, on_text, cancel)
        finally:
            self._cached = seq[:self._valid]

    def _generate(self, ids, seq, start, stats, max_new, temperature, top_p,
                  repetition_penalty, seed, on_text, cancel):
        check = cancel.check if cancel is not None else (lambda: None)
        check()
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        greedy = temperature <= 0 and repetition_penalty == 1.0
        res = None  # logits (or GPU argmax) for seq[pos], when prefill already produced it
        # The GPU prefill covers the prompt; for engines with the LM head on the
        # NPU it stops one token short and the NPU runs the last prompt token.
        gpu_end = len(ids) - 1 if self.npu_head else len(ids)
        if self.prefill is not None and gpu_end - start >= GPU_PREFILL_MIN:
            t = time.perf_counter()
            past = self.npu.read_kv(start) if start else (None, None)
            h, keys, values = self.prefill.run(ids[start:gpu_end], *past)
            self.npu.write_kv(start, keys, values)
            stats.add("gpu_prefill", time.perf_counter() - t)
            self._valid = gpu_end
            if not self.npu_head:
                res = self._logits(h, stats, need_full=not greedy)
            start = gpu_end
        elif self.npu is not None and hasattr(self.npu, "prefill") and len(ids) - start >= NPU_PREFILL_MIN:
            # the MoE engine: batched prefill on the NPU (qmoe_prefill.py), all
            # prompt tokens including the last, whose hidden state gives the logits
            t = time.perf_counter()
            h = self.npu.prefill(self.emb[ids[start:]].astype(np.float32), start, cancel=cancel)
            stats.add("moe_prefill", time.perf_counter() - t)
            self._valid = len(ids)
            timing = getattr(getattr(self.npu, "_prefill", None), "timing", None)
            if timing:
                stats.detail["moe_prefill"] = {"tokens": len(ids) - start, **timing}
            res = self._logits(np.asarray(h, np.float32), stats, need_full=not greedy)
            start = len(ids)
        for pos in range(start, len(ids) - 1):
            check()
            self._prefill_token(seq[pos], pos, stats)
            self._valid = pos + 1
        out, text_so_far = [], ""
        t_first = None
        pos = len(ids) - 1
        computed = len(ids) if res is not None else pos  # positions with valid K/V
        while len(out) < max_new:
            if res is None:
                check()
                res = self._decode(seq[pos], pos, stats, need_full=not greedy)
                computed = pos + 1
            self._valid = computed
            if greedy and self.gpu is not None:
                nxt = int(res)
            elif isinstance(res, tuple):  # (candidate ids, exact logits) from TwoStageHead
                cids, cand = res
                nxt = int(cids[self._sample(np.array(cand, np.float32), seq, temperature, top_p,
                                            repetition_penalty, rng, ids=cids)])
            else:
                nxt = self._sample(np.array(res, np.float32), seq, temperature, top_p,
                                   repetition_penalty, rng)
            res = None
            if t_first is None:
                t_first = time.perf_counter()
                stats.ttft = t_first - t0
            if nxt in self.eos:
                stats.finish_reason = "stop"
                break
            out.append(nxt)
            seq.append(nxt)
            pos += 1
            text = self.tok.decode(out)
            if on_text and not text.endswith("\ufffd"):
                stop = on_text(text[len(text_so_far):])
                text_so_far = text
                if stop:  # the caller saw a stop sequence
                    stats.finish_reason = "stop"
                    break
        stats.new_tokens = len(out)
        stats.decode_time = time.perf_counter() - t_first if t_first else 0.0
        self._valid = computed
        return self.tok.decode(out), stats

    @staticmethod
    def _sample(logits, seq, temperature, top_p, penalty, rng, ids=None):
        """Index into ``logits`` of the chosen token. ``ids`` maps a candidate
        subset (TwoStageHead) to token ids for the repetition penalty."""
        if penalty != 1.0:
            if ids is None:
                seen = np.unique(np.asarray(seq))
            else:
                seen = np.nonzero(np.isin(ids, np.asarray(seq)))[0]
            vals = logits[seen]
            logits[seen] = np.where(vals > 0, vals / penalty, vals * penalty)
        if temperature <= 0:
            return int(np.argmax(logits))
        # Only the 256 best tokens can matter for top-p sampling in practice;
        # sorting all 152k logits cost ~4 ms per token.
        pool = np.argpartition(logits, -256)[-256:] if logits.size > 256 else np.arange(logits.size)
        z = logits[pool] / temperature
        z = np.exp(z - z.max())
        p = z / z.sum()
        order = np.argsort(-p)
        keep = order[: int(np.searchsorted(np.cumsum(p[order]), top_p)) + 1]
        return int(pool[rng.choice(keep, p=p[keep] / p[keep].sum())])
