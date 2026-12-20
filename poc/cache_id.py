"""Identity of cached artifacts derived from a checkpoint.

Every cache built from model weights (the NPU packed weight buffers, the
iGPU prefill and LM-head ONNX graphs) is named by a key covering:

- the checkpoint: path, size and mtime of model.safetensors plus the
  contents of config.json / quantize_config.json (``checkpoint_id``), so a
  checkpoint replaced in place invalidates the NPU and GPU parts together;
- the code that produces it: either an explicit builder version or, for the
  packed buffers, the sources of the layout module and every local module it
  pulls in, transitively (``module_fingerprint``) plus the layout's settings
  (upper-case module constants, e.g. A16 chosen by an environment variable).

Artifacts are written atomically and accepted only with a complete manifest
(``publish`` / ``valid``): a file cut short by an interrupted build is
rebuilt, not loaded.
"""

import hashlib
import inspect
import json
import os
import sys
import types
from pathlib import Path

POC = Path(__file__).resolve().parent
CHECKPOINT_FILES = ("model.safetensors",)
CONFIG_FILES = ("config.json", "quantize_config.json")


def checkpoint_id(root):
    """Stable string for the checkpoint in directory ``root``."""
    root = Path(root)
    h = hashlib.sha256()
    for name in CHECKPOINT_FILES:
        st = (root / name).stat()
        h.update(f"{(root / name).resolve()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    for name in CONFIG_FILES:
        if (root / name).exists():
            h.update(name.encode() + b"\0" + (root / name).read_bytes())
    return h.hexdigest()[:16]


def _local_file(obj):
    f = getattr(obj, "__file__", None)
    if not f:
        return None
    p = Path(f).resolve()
    return p if p.suffix == ".py" and POC in p.parents else None


def _local_modules(mod, seen):
    if mod.__name__ in seen or _local_file(mod) is None:
        return
    seen[mod.__name__] = mod
    for v in vars(mod).values():
        if isinstance(v, types.ModuleType):
            _local_modules(v, seen)
        elif inspect.isclass(v) or inspect.isfunction(v):
            m = sys.modules.get(getattr(v, "__module__", ""), None)
            if m is not None:
                _local_modules(m, seen)


def module_fingerprint(*objs):
    """Hash of the sources of the local (poc/) modules defining ``objs``
    (modules, classes, functions or instances) and of every local module
    they reference, transitively; plus the modules' upper-case settings."""
    seen = {}
    for o in objs:
        if not isinstance(o, types.ModuleType):
            o = sys.modules[o.__module__]  # (an instance reports its class's module)
        _local_modules(o, seen)
    h = hashlib.sha256()
    for name in sorted(seen):
        mod = seen[name]
        h.update(name.encode() + b"\0" + _local_file(mod).read_bytes())
        consts = {k: repr(v) for k, v in vars(mod).items()
                  if k.isupper() and isinstance(v, (bool, int, float, str, tuple, list))}
        h.update(json.dumps(consts, sort_keys=True).encode())
    return h.hexdigest()[:16]


def key(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _manifest(path):
    return Path(str(path) + ".manifest.json")


def valid(path):
    """True if ``path`` was published completely: its manifest exists and
    every file it lists (``path`` and siblings such as ONNX external data)
    has the recorded size."""
    path, m = Path(path), _manifest(path)
    if not (path.exists() and m.exists()):
        return False
    try:
        sizes = json.loads(m.read_text())["sizes"]
    except (ValueError, KeyError):
        return False
    return path.name in sizes and all(
        (path.parent / n).exists() and (path.parent / n).stat().st_size == s for n, s in sizes.items())


def publish(path, build, **info):
    """Build ``path`` with ``build(tmp_path)`` in a private directory next to
    it, move every file it wrote into place (siblings such as ONNX external
    data first, ``path`` last) and write the manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = path.parent / f".{path.name}.{os.getpid()}.building"
    tmpdir.mkdir(exist_ok=True)
    try:
        build(tmpdir / path.name)
        sizes = {}
        for f in sorted(tmpdir.iterdir(), key=lambda f: f.name == path.name):
            sizes[f.name] = f.stat().st_size
            f.replace(path.parent / f.name)
        _manifest(path).write_text(json.dumps({"sizes": sizes, **info}, indent=1))
    finally:
        for f in tmpdir.iterdir():
            f.unlink()
        tmpdir.rmdir()
    return path
