"""Encryption at rest for the user's private data (RAG index, conversations,
evaluation set) with Windows DPAPI, bound to the current Windows user: no
password, and nothing readable to another account or after a reinstall of
Windows. Logs hold no document content and stay plain.

    write_bytes(path, data)      # MAGIC + CryptProtectData(data), written atomically
    data = read_bytes(path)      # Unreadable if the file belongs to another user / Windows
"""

import ctypes
import ctypes.wintypes as wt
import os
from pathlib import Path

MAGIC = b"XDNA1-DPAPI 1\n"
# optional entropy: a second process of this user must know it too (it is not a
# secret, only keeps other DPAPI users' blobs from being accepted as ours)
ENTROPY = b"xdna1-llm private data"
CRYPTPROTECT_UI_FORBIDDEN = 0x1


class Unreadable(Exception):
    """The file cannot be decrypted (another Windows user, another Windows
    installation, a damaged file) or is not ours."""


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data):
    buf = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def _take(blob):
    try:
        return ctypes.string_at(blob.pbData, blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob.pbData)


def protect(data):
    """DPAPI ciphertext of ``data`` (current user)."""
    src, _keep = _blob(bytes(data))
    ent, _keep2 = _blob(ENTROPY)
    out = _Blob()
    if not ctypes.windll.crypt32.CryptProtectData(ctypes.byref(src), None, ctypes.byref(ent), None, None,
                                                  CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out)):
        raise OSError(ctypes.GetLastError(), "CryptProtectData failed")
    return _take(out)


def unprotect(data):
    src, _keep = _blob(bytes(data))
    ent, _keep2 = _blob(ENTROPY)
    out = _Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(src), None, ctypes.byref(ent), None, None,
                                                    CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out)):
        raise Unreadable(f"DPAPI cannot decrypt it (error {ctypes.GetLastError()}): another Windows "
                         f"user or installation, or a damaged file")
    return _take(out)


def seal(data):
    """The file content for ``data``: MAGIC + DPAPI ciphertext."""
    return MAGIC + protect(data)


def unseal(raw, name="file"):
    if not raw.startswith(MAGIC):
        raise Unreadable(f"{name}: not an encrypted file of this project")
    return unprotect(raw[len(MAGIC):])


def write_bytes(path, data):
    """Encrypt ``data`` into ``path`` (via a temporary file and a rename)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(seal(data))
    os.replace(tmp, path)


def read_bytes(path):
    return unseal(Path(path).read_bytes(), Path(path).name)
