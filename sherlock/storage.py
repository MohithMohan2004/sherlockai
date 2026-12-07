"""Immutable, content-addressed evidence storage.

* Files are streamed to a temp file while SHA-256 is computed (no full read into memory).
* The final object lives at objects/<aa>/<bb>/<sha256> and is made read-only (0444).
* The client filename is NEVER used to build a path (no path traversal possible).
* Derived artefacts (video frames, thumbnails) go to a separate derived/ tree, so
  originals are never touched by analysis.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import socket
import struct
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from sherlock.config import get_settings
from sherlock.filetypes import sniff

CHUNK = 1024 * 1024
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class UploadTooLarge(Exception):
    pass


@dataclass
class StoredObject:
    sha256: str
    size: int
    mime: str
    storage_key: str
    already_existed: bool


def sanitize_filename(name: str) -> str:
    """Display-only filename: strip directories, control chars, and trim length."""
    name = unicodedata.normalize("NFC", name or "")
    name = name.replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C")
    name = name.strip().strip(".") or "unnamed"
    return name[:200]


def object_path(sha256: str) -> Path:
    if not SHA_RE.match(sha256):
        raise ValueError("invalid sha256")
    return get_settings().objects_dir / sha256[:2] / sha256[2:4] / sha256


def storage_key_for(sha256: str) -> str:
    return f"objects/{sha256[:2]}/{sha256[2:4]}/{sha256}"


def path_for_key(key: str) -> Path:
    parts = key.split("/")
    if len(parts) != 4 or parts[0] != "objects" or not SHA_RE.match(parts[3]):
        raise ValueError("invalid storage key")
    return object_path(parts[3])


def store_stream(stream: BinaryIO, max_bytes: int | None = None) -> StoredObject:
    s = get_settings()
    max_bytes = max_bytes if max_bytes is not None else s.max_upload_mb * 1024 * 1024
    tmp = s.tmp_dir / f"upload-{uuid.uuid4().hex}"
    h, size, head = hashlib.sha256(), 0, b""
    try:
        with open(tmp, "wb") as out:
            while True:
                chunk = stream.read(CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise UploadTooLarge(f"file exceeds {max_bytes} bytes")
                if len(head) < 8192:
                    head += chunk[: 8192 - len(head)]
                h.update(chunk)
                out.write(chunk)
        digest = h.hexdigest()
        mime = sniff(tmp, head)
        dest = object_path(digest)
        existed = dest.exists()
        if existed:
            # Same bytes already stored. Verify the stored copy is still intact.
            if sha256_file(dest) != digest:
                raise RuntimeError(f"stored object {digest} failed integrity check")
            tmp.unlink()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dest)
            os.chmod(dest, 0o444)
        return StoredObject(digest, size, mime, storage_key_for(digest), existed)
    finally:
        if tmp.exists():
            tmp.unlink()


def store_file(path: Path) -> StoredObject:
    with open(path, "rb") as fh:
        return store_stream(fh)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(storage_key: str, expected_sha256: str) -> bool:
    p = path_for_key(storage_key)
    return p.exists() and sha256_file(p) == expected_sha256


def derived_dir(evidence_id: str) -> Path:
    if not re.match(r"^[0-9a-f]{32}$", evidence_id):
        raise ValueError("invalid evidence id")
    d = get_settings().derived_dir / evidence_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def clear_derived(evidence_id: str) -> None:
    d = get_settings().derived_dir / evidence_id
    if d.exists():
        shutil.rmtree(d)


# ----------------------------------------------------------------- malware scan hook
def scan(path: Path) -> tuple[str, str]:
    """Returns (status, detail). status: clean | infected | not_scanned | error.

    Uses a ClamAV daemon (INSTREAM protocol) when SHERLOCK_CLAMAV_HOST is set.
    """
    host = get_settings().clamav_host
    if not host:
        return "not_scanned", "no scanner configured (set SHERLOCK_CLAMAV_HOST)"
    try:
        h, _, p = host.partition(":")
        with socket.create_connection((h, int(p or 3310)), timeout=30) as sock:
            sock.sendall(b"zINSTREAM\0")
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    sock.sendall(struct.pack("!L", len(chunk)) + chunk)
            sock.sendall(struct.pack("!L", 0))
            resp = sock.recv(4096).decode(errors="replace").strip("\0 \n")
        if resp.endswith("OK"):
            return "clean", resp
        if "FOUND" in resp:
            return "infected", resp
        return "error", resp
    except OSError as e:
        return "error", f"scanner unreachable: {e}"
