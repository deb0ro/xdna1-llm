"""The chat page's script under Node (tests/ui_test.mjs); skipped without node."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_chat_page_script():
    r = subprocess.run(["node", str(Path(__file__).with_name("ui_test.mjs"))],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
