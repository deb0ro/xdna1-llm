"""Download the model files the PoC needs, pinned and verified.

Every file comes from the Hugging Face revision in models.lock.json and must
match the recorded size and SHA-256; it is downloaded to a temporary name and
renamed only after the check, so an interrupted download is never taken for a
complete file. Files already present are verified, not downloaded again.

    python fetch_models.py                       # the default model (smol.DEFAULT_MODEL)
    python fetch_models.py qwen2.5-3b-w4 smollm2-135m
    python fetch_models.py --all
    python fetch_models.py --check               # verify what is there, no network

Standard library only (runs before the PoC's packages are installed).
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "models.lock.json").read_text())
DEFAULT_MODEL = "qwen2.5-1.5b-w4"   # = smol.DEFAULT_MODEL (not imported: no numpy yet)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, entry):
    return path.exists() and path.stat().st_size == entry["size"] and sha256(path) == entry["sha256"]


def download(url, dest, entry):
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            done = 0
            while block := r.read(1 << 22):
                f.write(block)
                done += len(block)
                if entry["size"] > 1 << 26:
                    print(f"\r  {dest.name}: {done / 2**20:,.0f} / {entry['size'] / 2**20:,.0f} MB", end="",
                          flush=True)
        if entry["size"] > 1 << 26:
            print()
        if not verified(tmp, entry):
            raise RuntimeError(f"{url}: size or SHA-256 differs from models.lock.json")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help=f"models (default: {DEFAULT_MODEL})")
    ap.add_argument("--all", action="store_true", help="every model in models.lock.json")
    ap.add_argument("--check", action="store_true", help="only verify the files already present")
    ap.add_argument("--dest", type=Path, default=HERE.parent / "models")
    args = ap.parse_args()
    names = list(LOCK) if args.all else (args.models or [DEFAULT_MODEL])
    unknown = [n for n in names if n not in LOCK]
    if unknown:
        ap.error(f"unknown model(s) {unknown}; known: {', '.join(LOCK)}")
    bad = []
    for name in names:
        print(f"{name}:")
        for part in LOCK[name]:
            d = args.dest / part["dir"]
            d.mkdir(parents=True, exist_ok=True)
            for entry in part["files"]:
                path = d / entry["name"]
                if verified(path, entry):
                    print(f"  ok  {part['dir']}/{entry['name']}")
                    continue
                if args.check:
                    print(f"  BAD {part['dir']}/{entry['name']} ({'missing' if not path.exists() else 'differs'})")
                    bad.append(path)
                    continue
                url = f"https://huggingface.co/{part['repo']}/resolve/{part['revision']}/{entry['name']}"
                print(f"  get {part['dir']}/{entry['name']} ({part['repo']}@{part['revision'][:10]})")
                download(url, path, entry)
    if bad:
        sys.exit(f"{len(bad)} file(s) missing or different")
    print("all files verified")


if __name__ == "__main__":
    main()
