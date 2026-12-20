"""setup.sh's installer preflight (EXT-021) on temporary git checkouts:
another commit or local changes stop the script before anything is
installed. No network, no installer run."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SETUP = Path(__file__).resolve().parents[1] / "setup.sh"


def _git_bash():
    """Git for Windows' bash (the one in System32 would be WSL's)."""
    git = shutil.which("git")
    if git is None:
        return None
    for base in Path(git).parents[:3]:        # ...\Git\cmd, ...\Git\mingw64\bin
        for c in (base / "bin" / "bash.exe", base / "usr" / "bin" / "bash.exe"):
            if c.exists():
                return str(c)
    b = shutil.which("bash")
    return b if b and "system32" not in b.lower() else None


BASH = _git_bash()
pytestmark = pytest.mark.skipif(BASH is None or shutil.which("git") is None, reason="needs bash and git")


def run(root, rev=None):
    env = dict(os.environ, XDNA1_ROOT=Path(root).as_posix(), SETUP_CHECK_ONLY="1")
    if rev:
        env["SETUP_SDR_REV"] = rev
    return subprocess.run([BASH, str(SETUP)], env=env, capture_output=True, text=True, timeout=60,
                          encoding="utf-8", errors="replace")


def checkout(root):
    sdr = root / "repos" / "midhatn__phoenix-sdr-dsp"
    sdr.mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", "-C", str(sdr), *a], check=True, capture_output=True, text=True).stdout
    git("init", "-q")
    (sdr / "install.py").write_text("raise SystemExit('must not run')\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
    return sdr, git("rev-parse", "HEAD").strip(), git


def test_no_checkout_passes(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 0 and "installer checkout ok" in r.stdout


def test_validated_clean_checkout_passes(tmp_path):
    _, rev, _ = checkout(tmp_path)
    assert run(tmp_path, rev).returncode == 0


def test_other_commit_stops(tmp_path):
    _, rev, _ = checkout(tmp_path)
    r = run(tmp_path, "0" * 40)
    assert r.returncode == 1 and "not the validated" in r.stderr


def test_local_changes_stop(tmp_path):
    sdr, rev, _ = checkout(tmp_path)
    (sdr / "install.py").write_text("print('patched')\n")
    r = run(tmp_path, rev)
    assert r.returncode == 1 and "local changes" in r.stderr
