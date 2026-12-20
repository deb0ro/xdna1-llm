#!/usr/bin/env bash
# Reproduce the toolchain + models for xdna1-llm on Windows (run in Git Bash).
#
#   bash poc/setup.sh                          # toolchain + the default model (qwen2.5-1.5b-w4)
#   bash poc/setup.sh qwen2.5-3b-w4 smollm2-135m   # toolchain + these models
#   bash poc/setup.sh --all                    # toolchain + every model
#
# Pinned: the phoenix-sdr-dsp installer commit (which pins XRT, mlir-aie and
# Peano with hashes; an existing checkout at another commit or with local
# changes stops the script), the PoC's Python packages (poc/requirements.txt)
# and every model file (poc/models.lock.json: Hugging Face revision, size and
# SHA-256; downloads are verified before use). Not pinned: the CPython 3.13
# patch release uv picks and the conda-forge llvm-tools (only llvm-objcopy is
# used, by the installer's wheel fix-up).
#
# XDNA1_ROOT overrides the project root; SETUP_CHECK_ONLY=1 only runs the
# installer checkout check (tests/test_setup_script.py).
#
# Prereqs: AMD NPU driver >= 32.0.20102.3930 (xrt-smi
# shows "NPU Phoenix"), Git, CMake, Visual Studio 2022/18 with C++ tools, uv.
# Optional: Node.js (runs the chat page's tests in poc/tests).
set -euo pipefail
ROOT=${XDNA1_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}

# 0. Preflight: an existing installer checkout must be the validated commit,
#    unmodified -- checked before anything is installed.
SDR="$ROOT/repos/midhatn__phoenix-sdr-dsp"
SDR_REV=${SETUP_SDR_REV:-67f06736e3f3e57ae952e4c79d2c393264d6b19a}   # (override: tests only)
if [ ! -d "$SDR/.git" ]; then
  :   # fetched in step 3
elif [ "$(git -C "$SDR" rev-parse HEAD)" != "$SDR_REV" ]; then
  echo "error: $SDR is at $(git -C "$SDR" rev-parse HEAD), not the validated $SDR_REV." >&2
  echo "       Check it out there (git -C \"$SDR\" checkout $SDR_REV) or move it away; not running its installer." >&2
  exit 1
elif [ -n "$(git -C "$SDR" status --porcelain)" ]; then
  echo "error: $SDR has local changes (git -C \"$SDR\" status); not running a modified installer." >&2
  exit 1
fi
[ "${SETUP_CHECK_ONLY:-0}" = 1 ] && { echo "installer checkout ok"; exit 0; }
mkdir -p "$ROOT/repos" "$ROOT/tools" "$ROOT/models"

# 1. CPython 3.13 (the XRT Windows SDK ships pyxrt for cp313 only)
uv python install 3.13
PY313=$(uv python find 3.13)

# 2. llvm-objcopy, needed by iron_setup's Peano wheel fix-up (kept local)
if [ ! -f "$ROOT/tools/llvmtools/Library/bin/llvm-objcopy.exe" ]; then
  (cd "$ROOT/tools" && curl -sL -o micromamba.tar.bz2 https://micro.mamba.pm/api/micromamba/win-64/latest \
     && tar -xjf micromamba.tar.bz2)
  MAMBA_ROOT_PREFIX=$(cygpath -w "$ROOT/tools/mamba") "$ROOT/tools/Library/bin/micromamba.exe" \
    create -y -p "$(cygpath -w "$ROOT/tools/llvmtools")" -c conda-forge llvm-tools
fi
export PATH="$ROOT/tools/llvmtools/Library/bin:$PATH"

# 3. XRT 2.21.75 SDK + mlir-aie v1.4.1 (IRON) + llvm-aie/Peano, via the pinned,
#    hash-checked installer from midhatn/phoenix-sdr-dsp
if [ ! -d "$SDR/.git" ]; then
  git init -q "$SDR"
  git -C "$SDR" fetch -q --depth 1 https://github.com/midhatn/phoenix-sdr-dsp "$SDR_REV"
  git -C "$SDR" checkout -q FETCH_HEAD
fi
(cd "$SDR" && "$PY313" -u install.py)

# 4. Extra Python packages for the PoC (pinned)
source "$ROOT/poc/env.sh"
"$IRONPY" -m pip install -r "$ROOT/poc/requirements.txt"

# 5. Models: pinned revisions, verified by size + SHA-256 (poc/models.lock.json).
#    Without arguments the default model: Qwen2.5-1.5B GPTQ-Int4 + its tokenizer.
"$IRONPY" "$ROOT/poc/fetch_models.py" "$@"

# 6. Quick self-test without the NPU
(cd "$ROOT/poc" && "$IRONPY" -B run_gates.py --cpu)
echo "done: source poc/env.sh && cd poc && \$IRONPY chat.py      (model: ${1:-qwen2.5-1.5b-w4})"
echo "      hardware gates: \$IRONPY run_gates.py"
