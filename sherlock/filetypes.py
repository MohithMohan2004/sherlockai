"""Content-based file type detection. The client-supplied extension / MIME type is
never trusted; it is only compared against the sniffed type to flag mismatches."""
from __future__ import annotations

import zipfile
from pathlib import Path

# mime -> (kind, canonical extensions)
TYPES: dict[str, tuple[str, tuple[str, ...]]] = {
    "application/pdf": ("document", (".pdf",)),
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ("document", (".docx",)),
    "text/plain": ("document", (".txt", ".log", ".md", ".csv", ".json")),
    "text/html": ("document", (".html", ".htm")),
    "message/rfc822": ("email", (".eml",)),
    "image/jpeg": ("image", (".jpg", ".jpeg")),
    "image/png": ("image", (".png",)),
    "image/gif": ("image", (".gif",)),
    "image/webp": ("image", (".webp",)),
    "image/tiff": ("image", (".tif", ".tiff")),
    "image/bmp": ("image", (".bmp",)),
    "video/mp4": ("video", (".mp4", ".m4v")),
    "video/quicktime": ("video", (".mov",)),
    "video/webm": ("video", (".webm", ".mkv")),
    "video/x-msvideo": ("video", (".avi",)),
    "audio/mpeg": ("audio", (".mp3",)),
    "audio/wav": ("audio", (".wav",)),
    "audio/ogg": ("audio", (".ogg", ".oga")),
    "audio/mp4": ("audio", (".m4a",)),
    "application/zip": ("archive", (".zip",)),
    "application/octet-stream": ("other", ()),
}
DANGEROUS_PREFIXES = (b"MZ", b"\x7fELF", b"#!", b"\xca\xfe\xba\xbe", b"\xcf\xfa\xed\xfe")
EMAIL_HEADERS = (b"from:", b"to:", b"subject:", b"date:", b"received:", b"message-id:", b"mime-version:", b"return-path:")


def sniff(path: Path, head: bytes | None = None) -> str:
    if head is None:
        with open(path, "rb") as fh:
            head = fh.read(8192)
    h = head
    if h.startswith(b"%PDF-"):
        return "application/pdf"
    if h.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if h.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
        return "image/webp"
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
        return "audio/wav"
    if h[:4] == b"RIFF" and h[8:12] == b"AVI ":
        return "video/x-msvideo"
    if h[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if h[:2] == b"BM" and len(h) > 14:
        return "image/bmp"
    if h[4:8] == b"ftyp":
        brand = h[8:12]
        if brand == b"qt  ":
            return "video/quicktime"
        if brand in (b"M4A ", b"M4B "):
            return "audio/mp4"
        return "video/mp4"
    if h.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if h.startswith(b"ID3") or h[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mpeg"
    if h.startswith(b"OggS"):
        return "audio/ogg"
    if h.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                if "word/document.xml" in z.namelist():
                    return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        except zipfile.BadZipFile:
            pass
        return "application/zip"
    if h.startswith(DANGEROUS_PREFIXES):
        return "application/x-executable"
    if _looks_text(h):
        low = h.lstrip().lower()
        if low.startswith((b"<!doctype html", b"<html")):
            return "text/html"
        lines = [ln.strip().lower() for ln in h.splitlines()[:30]]
        if sum(1 for ln in lines if ln.startswith(EMAIL_HEADERS)) >= 2:
            return "message/rfc822"
        return "text/plain"
    return "application/octet-stream"


def _looks_text(h: bytes) -> bool:
    if not h:
        return True
    if b"\x00" in h:
        return False
    try:
        h.decode("utf-8")
        return True
    except UnicodeDecodeError as e:
        # a multi-byte char may be cut at the end of the sniff window
        return e.start > len(h) - 4


def kind_of(mime: str) -> str:
    return TYPES.get(mime, ("other", ()))[0]


def is_allowed(mime: str, allow_unknown: bool, allow_archives: bool = True) -> bool:
    if mime == "application/x-executable":
        return False
    if mime == "application/zip":
        return allow_archives  # stored as a container; its members are extracted as separate evidence
    if mime in TYPES and mime != "application/octet-stream":
        return True
    return allow_unknown


def extension_matches(mime: str, ext: str) -> bool:
    exts = TYPES.get(mime, ("other", ()))[1]
    return not ext or not exts or ext.lower() in exts
