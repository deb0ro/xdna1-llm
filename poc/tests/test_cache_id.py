"""Cache identity (cache_id.py) and the JIT kernel hash (designs/kernel_hash.py)."""

import importlib
import os
import sys

import pytest

import cache_id
from designs import kernel_hash as kh


def checkpoint(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"w" * 64)
    (tmp_path / "config.json").write_text('{"layers": 2}')
    return tmp_path


def test_checkpoint_id_follows_weights_and_config(tmp_path):
    root = checkpoint(tmp_path)
    a = cache_id.checkpoint_id(root)
    (root / "config.json").write_text('{"layers": 3}')
    b = cache_id.checkpoint_id(root)
    st = (root / "model.safetensors").stat()
    os.utime(root / "model.safetensors", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    c = cache_id.checkpoint_id(root)
    (root / "quantize_config.json").write_text('{"bits": 4}')
    d = cache_id.checkpoint_id(root)
    assert len({a, b, c, d}) == 4


@pytest.fixture
def local_pkg(tmp_path, monkeypatch):
    """A layout that re-exports a packer from another local module."""
    pkg = tmp_path / "fp_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "packer.py").write_text("import os\nA16 = os.environ.get('FP_A16', '1') != '0'\n"
                                   "def pack_weights():\n    return 1\n")
    (pkg / "layout.py").write_text("from fp_pkg.packer import *  # noqa\n")
    monkeypatch.setattr(cache_id, "POC", tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    def load():
        for m in [m for m in sys.modules if m.startswith("fp_pkg")]:
            del sys.modules[m]
        importlib.invalidate_caches()
        import fp_pkg.layout
        return fp_pkg.layout
    return pkg, load


def test_fingerprint_covers_reexported_packer(local_pkg):
    pkg, load = local_pkg
    a = cache_id.module_fingerprint(load())
    (pkg / "packer.py").write_text((pkg / "packer.py").read_text().replace("return 1", "return 2"))
    assert cache_id.module_fingerprint(load()) != a


def test_fingerprint_covers_settings(local_pkg, monkeypatch):
    _, load = local_pkg
    monkeypatch.setenv("FP_A16", "1")
    a = cache_id.module_fingerprint(load())
    monkeypatch.setenv("FP_A16", "0")
    assert cache_id.module_fingerprint(load()) != a


def test_fingerprint_of_instance_uses_its_class_module(local_pkg):
    pkg, load = local_pkg
    (pkg / "reader.py").write_text("class Reader:\n    pass\n")
    load()                                   # (drops an earlier test's fp_pkg)
    import fp_pkg.reader
    assert cache_id.module_fingerprint(fp_pkg.reader.Reader()) == cache_id.module_fingerprint(fp_pkg.reader)


def test_publish_is_atomic_and_valid_checks_sizes(tmp_path):
    path = tmp_path / "m.onnx"

    def build(p):
        (p.parent / (p.name + ".data")).write_bytes(b"d" * 100)
        p.write_bytes(b"m" * 10)
    cache_id.publish(path, build)
    assert cache_id.valid(path)
    assert not list(tmp_path.glob(".*building"))
    (tmp_path / "m.onnx.data").write_bytes(b"d" * 50)       # external data cut short
    assert not cache_id.valid(path)


def test_failed_build_leaves_nothing(tmp_path):
    path = tmp_path / "m.bin"

    def build(p):
        p.write_bytes(b"partial")
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        cache_id.publish(path, build)
    assert list(tmp_path.iterdir()) == []
    assert not cache_id.valid(path)


def test_file_without_manifest_is_not_valid(tmp_path):
    (tmp_path / "old.bin").write_bytes(b"x")
    assert not cache_id.valid(tmp_path / "old.bin")


def test_kernel_hash_follows_local_includes(tmp_path, monkeypatch):
    monkeypatch.setattr(kh, "KERNELS", tmp_path)
    (tmp_path / "k.cc").write_text('#include "a.h"\n#include <aie_api/aie.hpp>\n')
    (tmp_path / "a.h").write_text('#include "b.h"\n')
    (tmp_path / "b.h").write_text("int x = 1;\n")
    assert kh.kernel_sources("k.cc") == ["k.cc", "a.h", "b.h"]
    h = kh.kernel_hash("k.cc")
    (tmp_path / "b.h").write_text("int x = 2;\n")
    assert kh.kernel_hash("k.cc") != h
    assert kh.kernel_hash("k.cc", extra="-DX") != kh.kernel_hash("k.cc")


def test_bf16_designs_pass_a_kernel_hash():
    """Every engine design takes the kernel hash as a compile-time argument."""
    pytest.importorskip("aie")
    import importlib
    import inspect
    for name in ("engine", "engine_long", "qwen_engine", "qwen_engine_long", "q15_engine",
                 "q15w4_engine", "q15h2_engine", "q3w4_engine", "q3w7_engine", "q3h2_engine"):
        mod = importlib.import_module(f"designs.{name}")
        assert len(mod.KERNEL_HASH) == 16, name
        src = inspect.getsource(mod)
        assert 'kernels: CompileTime[str] = ""' in src, name
