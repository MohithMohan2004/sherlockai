"""Unit tests: storage/chain of custody, type sniffing, dates, confidence, audit chain."""
import io
import os
import stat

import pytest

from sherlock import audit, storage
from sherlock.confidence import calibration_report, combine, f
from sherlock.dates import find_dates, parse_metadata_date
from sherlock.db import session_scope
from sherlock.filetypes import extension_matches, is_allowed, sniff
from sherlock.models import AuditEntry


def test_store_hashes_and_makes_original_read_only():
    data = b"hello evidence\n" * 1000
    obj = storage.store_stream(io.BytesIO(data))
    import hashlib
    assert obj.sha256 == hashlib.sha256(data).hexdigest()
    p = storage.object_path(obj.sha256)
    assert p.read_bytes() == data
    assert not (os.stat(p).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)), "original must be read-only"
    again = storage.store_stream(io.BytesIO(data))
    assert again.already_existed and again.sha256 == obj.sha256
    assert storage.verify(obj.storage_key, obj.sha256)


def test_upload_size_limit_cleans_up(isolated):
    with pytest.raises(storage.UploadTooLarge):
        storage.store_stream(io.BytesIO(b"x" * 2048), max_bytes=1024)
    assert list(isolated.tmp_dir.iterdir()) == []


@pytest.mark.parametrize("raw,expected", [
    ("../../etc/passwd", "passwd"), ("..\\..\\windows\\system32\\x.dll", "x.dll"),
    ("normal name.pdf", "normal name.pdf"), ("\x00\x1bevil.txt", "evil.txt"), ("..", "unnamed"),
])
def test_filenames_are_display_only(raw, expected):
    assert storage.sanitize_filename(raw) == expected


def test_storage_keys_cannot_escape():
    for bad in ("objects/../../etc/passwd", "../x", "objects/aa/bb/" + "g" * 64):
        with pytest.raises(ValueError):
            storage.path_for_key(bad)


def test_sniffing(tmp_path):
    cases = {b"%PDF-1.7\n...": "application/pdf", b"\xff\xd8\xff\xe0JFIF": "image/jpeg",
             b"MZ\x90\x00": "application/x-executable", b"plain text here": "text/plain",
             b"From: a@b.c\nTo: d@e.f\nSubject: x\n\nbody": "message/rfc822",
             b"\x00\x00\x00\x18ftypmp42": "video/mp4"}
    for i, (head, mime) in enumerate(cases.items()):
        p = tmp_path / f"f{i}"
        p.write_bytes(head)
        assert sniff(p) == mime
    assert not is_allowed("application/x-executable", allow_unknown=True)
    assert not extension_matches("text/plain", ".jpg")
    assert extension_matches("image/jpeg", ".JPEG")


def test_dates():
    hits = find_dates("The gate opened at 02:10 on 2026-03-01 and again on March 3, 2026; also 04/05/2026.")
    assert [h.iso for h in hits] == ["2026-03-01T02:10:00", "2026-03-03", "2026-05-04"]
    assert "ambiguous_day_month" in hits[2].flags
    assert parse_metadata_date("2026:03:01 02:10:14")[0] == "2026-03-01T02:10:14"
    assert parse_metadata_date("D:20260302090000+05'30'")[0] == "2026-03-02T09:00:00"


def test_confidence_is_explainable():
    c = combine(0.75, [f("hedged_language", 0.8, "x"), f("corroborated", 1.2, "y")])
    assert c == pytest.approx(0.72)
    assert combine(0.99, [f("x", 2.0, "")]) == 0.99  # clamped
    rows = calibration_report([(0.9, True), (0.85, False), (0.1, False)])
    assert rows[-1]["n"] == 2 and rows[-1]["observed_approval_rate"] == 0.5


def test_audit_chain_detects_tampering():
    for i in range(5):
        audit.record("test.action", actor="t", details={"i": i})
    with session_scope() as s:
        assert audit.verify_chain(s) == {"ok": True, "entries_checked": 5}
        row = s.get(AuditEntry, 3)
        row.details = {"i": 999}  # tamper
    with session_scope() as s:
        r = audit.verify_chain(s)
        assert not r["ok"] and r["broken_at_id"] == 3
