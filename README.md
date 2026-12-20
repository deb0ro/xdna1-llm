# xdna1-llm: LLMs on the first-generation Ryzen AI NPU (XDNA1), on Windows

Large language models running natively on the **XDNA1 NPU** (Phoenix / Hawk Point, e.g. Ryzen 7
7840HS / 8845HS) under **Windows 11**, with an OpenAI-compatible server and a local chat app that
answers from your own documents. Every decoder layer runs on the NPU; the CPU only tokenizes,
samples and orchestrates. The iGPU (Radeon 780M) is optional.

AMD's Ryzen AI software supports only CNN INT8 models on XDNA1 (LLMs are XDNA2-only), so this
project writes its own AIE kernels and dataflow designs with
[MLIR-AIE / IRON](https://github.com/Xilinx/mlir-aie) and the Peano (llvm-aie) compiler, and drives
the NPU through XRT. It grew out of a survey of the public XDNA1 projects (see
[Acknowledgments](#acknowledgments)); the core single-dispatch decoder design was ported from
[hawkpoint-npu-llm](https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm) (Linux) to Windows.

> Status: a research proof of concept, measured on one machine (Ryzen 7 8845HS, 2 × 16 GB
> DDR5-5600, NPU driver 32.0.20102.3930, firmware 1.5.5.391). It works and is tested, but expect
> rough edges.

## What runs where

| Device | Work |
|---|---|
| **NPU (XDNA1, AIE2, 16 TOPS INT8)** | all decoder layers in **one dispatch per token**: W4A8 GEMV (int4 weights from the official GPTQ checkpoints, 15-bit activations), 7 weight streams, two attention hubs with online softmax, K/V cache in DDR with a dynamic window; for Qwen3-30B-A3B one dispatch per layer; document embeddings (Qwen3-Embedding-0.6B GEMMs) |
| **CPU** | tokenizer, embeddings lookup, LM head shortlist rescoring, sampling, prefix cache, MoE router, RAG search |
| **iGPU** (optional, `--placement npu+gpu`) | prompt prefill and LM head via ONNX Runtime DirectML; the K/V cache is handed to the NPU |

Default placement is **`npu+cpu`**: the iGPU stays idle (free for games, video or another model).

## Models and results

| Model (`--model`) | Context | NPU step, position 0 → 2047 | Chat decode `npu+cpu` | Chat decode `npu+gpu` | Top-1 agreement vs FP32 (same weights) |
|---|---:|---:|---:|---:|---:|
| **`qwen2.5-1.5b-w4`** (default) | 2048 | 24.9 → 40.6 ms | 23.7 tok/s | 32.7 tok/s | 98.0 % |
| `qwen2.5-3b-w4` | 2048 | 47.6 → 68.2 ms | 14.0 tok/s | 16.9 tok/s | 94.8 % |
| `qwen3-30b-a3b` (MoE, GPTQ-Int4) | 2048 | 73 ms (49 dispatches) | ~12 tok/s | ~12 tok/s | 39/39 |
| `qwen2.5-1.5b` (BF16) | 512 | – | – | 10.9 tok/s | 99.5 % |
| `qwen2.5-0.5b` (BF16) | 512 | 30.8 → 42.3 ms (to 511) | 30.3 tok/s | 33.5 tok/s | 99.1 % |
| `smollm2-135m` (BF16) | 1024 | 8.4 ms | 88 tok/s | 101 tok/s | 89.6 % (bf16 ref.) |

- *NPU step* is one forward pass of all layers; *chat decode* is end to end (tokenizer, LM head,
  sampling) for short prompts and 128 new tokens (`poc/bench.py`, median of 3).
- With `npu+cpu` the LM head runs on the CPU (int4 shortlist + exact rescoring: 17 ms per token
  for 1.5B, 23 ms for 3B, against 6–7 ms on the iGPU), which is most of the gap. Prompts are
  prefilled on the NPU token by token: time to first token for a ~30-token prompt is 0.9 s (1.5B)
  and 1.8 s (3B), against 0.14 / 0.19 s with the iGPU prefill. The MoE prefills on the NPU in
  batches of 64 tokens (~27 ms/token) in both placements.
- Top-1 agreement is teacher-forced against an FP32 NumPy reference of the same checkpoint (for
  the W4 models: the dequantized GPTQ weights).
- **Decode is bound by the NPU's shim DMA bandwidth** (one stream ~7 GB/s, 8 streams ~42 GB/s
  together); GEMV compute takes about as long as the weight stream, so there is no headroom left
  on this path. NPU timings drift by ~5 % between runs and days.
- For comparison, llama.cpp on the same machine: Qwen2.5-1.5B F16 17.9 tok/s on the CPU and 25.8
  on the iGPU (Vulkan); Qwen3-30B-A3B Q3_K_M ~32 tok/s on the iGPU. Raw speed is not where the NPU
  wins: it frees the CPU (~0.2–1 core while generating) and the iGPU.

Sampling with `temperature > 0` draws from the LM head's shortlist (top-64 of an int4 head for the
W4 models, top-256 logits otherwise), so `top_p` and `repetition_penalty` act inside it. Greedy
output matches the full head.

## Chat with your documents (RAG)

The chat page and the API can answer from your own files (PDF with a text layer, DOCX, text,
Markdown, source code), all local:

- Chunks (~1200 characters, page or line ranges kept for citations) are embedded with
  **Qwen3-Embedding-0.6B**: on the NPU when no chat model holds it (~600 tok/s from Python,
  ~950 tok/s with the optional native Rust host in `poc/native/qembed_host`), otherwise and for
  queries on the CPU with the same weights (cosine ≥ 0.9999 between the two). A canary text in
  every NPU batch catches silently wrong NPU results; the batch then falls back to the CPU.
- Search: cosine similarity + BM25, fused by reciprocal rank fusion; questions in another
  language than a document are handled per document language.
- A retrieval gate (`rag.GATE_SCORE`): when no excerpt is similar enough, the model answers
  from its own knowledge and the answer is marked "not based on your documents"; in strict mode
  the server says the documents do not cover the question without running a model.
- The index is encrypted at rest with Windows DPAPI (only your Windows account can read it) and
  written atomically.

Note: the NPU can be used by one model at a time. While a chat model is loaded, documents are
indexed on the CPU.

## Quick start

Requirements: Windows 11, a Ryzen with an XDNA1 NPU (`xrt-smi examine` shows "NPU Phoenix"), the
AMD NPU driver ≥ 32.0.20102.3930, Git for Windows (Git Bash), CMake, Visual Studio 2022 or newer
with the C++ tools, [uv](https://github.com/astral-sh/uv), ~10 GB of disk for the toolchain and
the default model. Optional: Node.js (runs the chat page's tests).

```bash
git clone https://github.com/deb0ro/xdna1-llm && cd xdna1-llm
bash poc/setup.sh                        # toolchain + the default model (pinned, verified)
bash poc/setup.sh qwen2.5-3b-w4          # ... + more models (or --all)
source poc/env.sh && cd poc
$IRONPY chat.py                          # terminal chat (/reset, /stats, /exit)
$IRONPY chat.py --model qwen2.5-3b-w4 --prompt "Why is the sky blue?"
$IRONPY server.py                        # OpenAI API + chat page on http://127.0.0.1:8910/
$IRONPY server.py --placement npu+gpu    # ... with the iGPU prefill and LM head
$IRONPY run_gates.py                     # regression gates (CPU tests + NPU / iGPU)
```

Double-clicking `poc/launch_chat.cmd` opens the chat as an Edge app window and starts the server
if it is not running (and stops it when the window closes).

`setup.sh` pins everything it installs: the commit of
[midhatn/phoenix-sdr-dsp](https://github.com/midhatn/phoenix-sdr-dsp)'s installer, which itself
pins XRT 2.21.75, mlir-aie 1.4.1 and Peano with hashes (an existing checkout at another commit or
with local changes stops the script); the Python packages (`poc/requirements.txt`); every model
file (Hugging Face revision, size and SHA-256 in `poc/models.lock.json`). Not pinned: the CPython
3.13 patch release uv picks and the conda-forge llvm-tools (only `llvm-objcopy` is used).

Side effects of the toolchain installer: it adds a global git `safe.directory` entry for the
mlir-aie checkout and sets the user variable `PEANO_INSTALL_DIR`. Everything else stays in the
repository folder (`repos/`, `tools/`, `models/`, `cache/` are git-ignored).

The first start of each model compiles its NPU designs (minutes); they are cached in
`~/.npu/cache` and the packed weights in `cache/packed`.

### Rules of thumb

- **Only one process can hold the NPU.** A running `server.py` blocks `chat.py` and the gates,
  and vice versa (`hw_context` error 0xc01e0009).
- Qwen3-30B-A3B needs ~17 GB of free RAM (15.4 GB of packed weights).
- Every process with an NPU engine switches the NPU power mode to `performance` and restores it
  on exit (`poc/npu_power.py`; `XDNA_NPU_PMODE=keep` leaves it alone). After a hard kill, restore
  it with `xrt-smi configure --pmode default`.

## OpenAI-compatible server

`poc/server.py` (standard library only, binds to 127.0.0.1:8910):

- `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, streaming as
  server-sent events, `stop`, `usage`, `x_xdna1_stats` (per-device timings, TTFT, tok/s).
- One model is loaded at a time; a request for another model switches (a few seconds once its
  designs are compiled). `POST /v1/x/load` switches in the background.
- Documents: `GET/POST/DELETE /v1/x/docs`; a chat request with `"x_rag": true` (or
  `{"k": 6, "docs": [ids], "strict": true}`) gets the matching excerpts and returns
  `x_xdna1_sources` / `x_xdna1_grounded`.
- Cancelling: closing the connection or `POST /v1/x/cancel {"id": x_request_id}` stops a request
  at the next safe point (between tokens or NPU dispatches).
- `GET /v1/x/system`: CPU / iGPU / NPU / RAM load for the chat page's charts (Windows
  performance counters).
- No tool calling or structured output (requests asking for it get 400). No CORS unless
  `--cors-origin`; requests from other web origins and DNS-rebinding Host headers are refused;
  `--api-key` requires a bearer token.

## How it works

- **Single-dispatch decoder** (from hawkpoint-npu-llm, ported to the mlir-aie v1.4.1
  `Runtime(seq_fn)` API): weights stream from DDR through the shim DMA into GEMV tiles; hub tiles
  run attention; one NPU dispatch computes all layers of one token.
- **W4A8 / W4A16 GEMV** (`kernels/q15w4_gemv.cc`): native int8 × int4 MACs
  (`mac_4x16_16x8`) on the official GPTQ-Int4 weights; 15-bit activations as high/low int8 rows of
  the same MAC (Qwen2.5-3B top-1 86.5 → 94.8 %). Round-to-nearest int4 breaks Qwen 1.5B; GPTQ
  does not.
- **Context 2048**: online-softmax attention hubs on `aie::mmul<8,8,4>`, K/V chunks in tile order,
  and one template design for every window size with two instruction words patched per step
  (`dyn_window.py`) instead of a design per bucket.
- **Qwen3-30B-A3B MoE**: 49 dispatches per token with the router on the CPU, offsets patched into
  the instruction stream (found by diffing compiled designs), batched NPU prefill (64 tokens,
  two batches pipelined).
- **Cache identity** (`cache_id.py`): packed weights and ONNX graphs are keyed by the checkpoint
  and a transitive fingerprint of the code that builds them, published atomically with a
  manifest; the IRON JIT cache key gets a hash of the kernel sources and their `#include`s
  (`designs/kernel_hash.py`), because IRON's own key ignores kernel sources, compile flags and
  imported module constants.

### Lessons learned on XDNA1 / llvm-aie (Windows)

- GEMV core program memory is 16 KB: measure `.text` with `llvm-size` before adding kernel code.
- llvm-aie miscompiles helpers that take two FP32 vectors by value unless they are
  `always_inline`; 32-lane float `aie::sub` gives a wrong low half (use 16-lane float ops);
  `vector<float,4>` is unsupported.
- Matrix-unit loads need 32-byte alignment; misaligned loads silently read other data.
- Shim buffer descriptors: 3 dimensions + repeat (a 4th fails), repeat count ≤ 64. The hardware
  DMA task queue of a channel holds 4 entries: more tasks between waits are dropped silently and
  the NPU can hang.
- XRT buffer offsets are only valid below 4 GiB; the NPU holds ~5 hardware contexts (a 6th fails
  with 0xc01e0009); register an xclbin once per process; the first dispatch of a new hardware
  context can return wrong results (warm it up); two concurrent dispatches in two contexts time
  out.
- NPU buffers count against the same WDDM video memory budget as the iGPU (~15.6 GiB per
  process on a 32 GB machine): next to a large iGPU model the NPU returns NaNs without an error
  (hence the embedder's canary).
- The NPU runs at 1.8 GHz in default / performance / turbo, ~1.0 GHz in balanced, 0.8 GHz in
  powersaver; the default mode down-clocks during the host gaps of many-dispatch workloads (MoE
  5–8 % slower than `performance`).
- The fixed IRON call overhead (~0.5–1.6 ms per dispatch from Python) matters for many-dispatch
  workloads; a C++ host can dispatch in ~37 µs.

## Tests and regression gates

```bash
$IRONPY run_gates.py          # CPU tests + NPU / iGPU gates (~10 min with a warm compile cache)
$IRONPY run_gates.py --cpu    # CPU tests only (pytest, no NPU, GPU or model files)
$IRONPY run_gates.py --full   # + accuracy against the FP32 reference (~16 GB RAM)
$IRONPY run_gates.py --moe    # + Qwen3-30B-A3B window, accuracy and batched prefill (~17 GB RAM)
```

| Gate | Checks |
|---|---|
| `tests/` (pytest) | K/V layouts, cache identity, kernel hashes, server API and its error handling, cancelling, RAG store / search / DPAPI index, chat page script (Node) |
| `test_hub.py` | online-softmax attention hub against NumPy attention |
| `test_dyn_window.py` | the dynamic window is bit-identical to per-bucket designs (hidden state, new K/V, whole cache) |
| `check_prefill_paths.py` | the three iGPU prefill paths agree (cos ≥ 0.9999) |
| `check_handoff.py` | K/V write / read round trip; NPU-only vs iGPU prefill → NPU (cos ≥ 0.99) |
| `validate_embed.py` | NPU document embeddings vs the CPU path (cos ≥ 0.999), same retrieval |
| `--full`: `validate_q15.py` | top-1 and cosine vs FP32 (3B ≥ 92 %, 1.5B ≥ 96 %) |
| `--moe`: `validate_moe_prefill.py`, … | batched MoE prefill vs token-by-token decode, with negative controls that must fail |

Every hardware script exits non-zero on failure. Code comments refer to findings of internal
review rounds by id (`EXT-0xx`, `ASTRA-0xx`).

## Repository layout

| Path | Contents |
|---|---|
| `poc/smol.py` | model registry (`MODELS`), placements, the `SmolLM` front end used by chat and server |
| `poc/designs/` | IRON dataflow designs (`q3h2_engine.py` 3B, `q15w4_engine.py` 1.5B W4, `qmoe_*` MoE, …) |
| `poc/kernels/` | AIE C++ kernels (GEMV, attention hubs, MoE experts and prefill) |
| `poc/server.py`, `poc/ui/` | OpenAI-compatible server and the chat page |
| `poc/rag.py`, `poc/qembed.py`, `poc/secure_store.py` | documents: store, search, NPU/CPU embedder, DPAPI |
| `poc/gpu_prefill.py`, `gpu_head.py`, `gpu_attention.py` | optional DirectML iGPU paths |
| `poc/cpu_ref.py`, `moe_ref.py` | FP32 / bf16 NumPy references |
| `poc/validate_*.py`, `test_*.py`, `check_*.py`, `run_gates.py`, `tests/` | gates and tests |
| `poc/bench*.py`, `probe_*.py`, `sim_*.py`, `debug_*.py` | measurements, hardware probes, kernel emulations and debugging tools kept for reference |

## Limitations

- Context: 2048 for the W4 models and the MoE, 512 for the BF16 Qwen models, 1024 for SmolLM.
- One request at a time (no batching of conversations); one model loaded at a time.
- Only the listed Qwen2.5 / Qwen3 / SmolLM2 architectures; adding a model means a layout, a
  design and usually kernel changes.
- Windows only as set up here (the designs themselves are plain IRON and the Linux XDNA driver
  runs IRON too, but the host code uses Windows APIs for monitoring and DPAPI).
- Tested on one machine.

## Acknowledgments

The public XDNA1 projects surveyed when this started (2026):

| Repository | OS | What it brings | Use here |
|---|---|---|---|
| [c8dhjp4tyv-bit/hawkpoint-npu-llm](https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm) | Linux | SmolLM2-135M / Qwen2.5-0.5B, whole decoder in one NPU dispatch | **core engine design and AIE kernels (ported)** |
| [midhatn/phoenix-sdr-dsp](https://github.com/midhatn/phoenix-sdr-dsp) | Windows | native Windows IRON / XRT toolchain (XRT SDK, mlir-aie, Peano) | **toolchain installer** |
| [jdominick05/ignite-xdna](https://github.com/jdominick05/ignite-xdna) | Windows | NPU characterization (clocks, DDR bandwidth, dispatch cost) | measured limits |
| [hnws/xdna1-npu-lab](https://github.com/hnws/xdna1-npu-lab) | Linux | YOLO, GEMM, per-layer LLM offload | dispatch overhead kills per-GEMM offload |
| [FireBurn/ggml-xdna1](https://github.com/FireBurn/ggml-xdna1) | Linux | GGML backend over DRM, INT8 GEMM | prefill offload ideas |
| [drakosha/whisper-xdna](https://github.com/drakosha/whisper-xdna) | Linux | Whisper encoder on the NPU | the "free the CPU" principle |
| [Scottcjn/open-xdna](https://github.com/Scottcjn/open-xdna), [dinosauria123/lemonade-xdna1](https://github.com/dinosauria123/lemonade-xdna1), [Jonas-Augustinus-Linus/ryzen-npu-linux](https://github.com/Jonas-Augustinus-Linus/ryzen-npu-linux) | Linux | bring-up, matmul, GEMM offload experiments | context |

Thanks also to the [MLIR-AIE](https://github.com/Xilinx/mlir-aie) and
[llvm-aie](https://github.com/Xilinx/llvm-aie) projects and to the Qwen and SmolLM teams for
the open weights.

## License

Apache License v2.0 with LLVM Exceptions, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Code
ported from hawkpoint-npu-llm keeps its license notice in
[poc/LICENSE.hawkpoint-npu-llm](poc/LICENSE.hawkpoint-npu-llm).
