"""CPU-only regression tests (no NPU, no GPU, no model files):

    $IRONPY -B -m pytest tests

The hardware gates are separate scripts (run_gates.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
