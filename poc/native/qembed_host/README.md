# qembed_host — native host work of the NPU embedding engine

Rust (PyO3) module used by `poc/qembed.py`: RMSNorm, qk-norm + RoPE, causal GQA
attention, residual and SiLU of one Qwen3-Embedding layer, each one pass over
the rows in rayon threads with the GIL released, writing bf16 straight into
the NPU's input buffers. Without the module (or with `XDNA_EMBED_NATIVE=0`)
qembed falls back to numpy.

Build (once, into the project's ironenv):

```bash
# Rust, user-level, GNU toolchain (no MSVC / Windows SDK needed)
rustup-init.exe -y --default-host x86_64-pc-windows-gnu --profile minimal
source poc/env.sh
$IRONPY -m pip install maturin==1.10.2
cd poc/native/qembed_host
VIRTUAL_ENV="$(cygpath -w $(dirname $(dirname $IRONPY)))" PATH="$HOME/.cargo/bin:$PATH" \
  $IRONPY -m maturin develop --release
```

Built with `-C target-cpu=native` (`.cargo/config.toml`): the binary is for this
machine. Tests: `poc/tests/test_qembed_native.py` (against the numpy reference).
