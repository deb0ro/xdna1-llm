"""The pinned install (models.lock.json, fetch_models.py) covers what smol.py loads."""

import fetch_models
import smol


def test_default_model_matches():
    assert fetch_models.DEFAULT_MODEL == smol.DEFAULT_MODEL


def test_every_model_is_pinned_with_weights_and_tokenizer():
    for name, spec in smol.MODELS.items():
        files = {(p["dir"], f["name"]) for p in fetch_models.LOCK[name] for f in p["files"]}
        assert (spec["dir"], "config.json") in files, name
        assert (spec["dir"], "model.safetensors") in files, name
        assert (spec.get("tokenizer_dir", spec["dir"]), "tokenizer.json") in files, name
    for parts in fetch_models.LOCK.values():
        for p in parts:
            assert len(p["revision"]) == 40
            assert all(len(f["sha256"]) == 64 and f["size"] > 0 for f in p["files"])


def test_interrupted_or_wrong_download_leaves_nothing(tmp_path, monkeypatch):
    import io

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", lambda url, timeout: Resp(b"short"))
    entry = {"name": "model.safetensors", "size": 100, "sha256": "0" * 64}
    try:
        fetch_models.download("https://example/x", tmp_path / "model.safetensors", entry)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a wrong download must fail")
    assert list(tmp_path.iterdir()) == []
