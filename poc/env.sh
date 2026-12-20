# Source from Git Bash: environment for the Windows IRON/XRT toolchain.
#   source poc/env.sh        (from anywhere: paths follow this file's location)
_XDNA1_POC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export XDNA1_ROOT=${XDNA1_ROOT:-$(dirname "$_XDNA1_POC")}
export IRON_ROOT=$XDNA1_ROOT/repos/midhatn__phoenix-sdr-dsp/third_party/mlir-aie
export IRONPY=$IRON_ROOT/ironenv/Scripts/python.exe
PEANO_INSTALL_DIR=$(cygpath -w "$IRON_ROOT/ironenv/Lib/site-packages/llvm-aie" 2>/dev/null \
                    || echo "$IRON_ROOT/ironenv/Lib/site-packages/llvm-aie")
export PEANO_INSTALL_DIR
export PYTHONUTF8=1
unset _XDNA1_POC
