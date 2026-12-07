"""Tests for the pipeline improvements: structured data, time anchoring, entity aliases, container
expansion (email attachments, ZIP with safety limits), PDF revision recovery, provenance groups and
scene-aware frame planning."""
import io
import zipfile
from email.message import EmailMessage

import pytest
from sqlalchemy import select

from sherlock import services
from sherlock.agents.base import EvidenceRef
from sherlock.agents.forensic import _pdf_revisions
from sherlock.agents.relationship import _compatible
from sherlock.agents.textanalysis import rule_extract
from sherlock.db import session_scope
from sherlock.dates import find_dates, find_times
from sherlock.extractors import _paragraph_segments, plan_frame_times, structured_segments
from sherlock.models import EvidenceItem, User
from sherlock.schemas import AgentOutput
from sherlock.security import hash_password
from sherlock.store import display_name, norm_name


class _LocalRef(EvidenceRef):
    """EvidenceRef reading from a plain file path (no content-addressed store needed)."""
    local = None

    @property
    def path(self):
        return self.local


def _ev(eid="e" * 32, label="EV-0001", path=None):
    ev = _LocalRef(eid, label, "f.txt", "0" * 64, "text/plain", "document", "objects/00/00/" + "0" * 64, {}, "clean")
    ev.local = path
    return ev


# ------------------------------------------------------------------ structured data
def test_json_records_are_rendered_with_field_names():
    text = '{"device": "CC-400", "readings": [{"time": "2026-09-14T23:04:58", "compressor": "off"},' \
           ' {"time": "2026-09-14T23:30:00", "compressor": "off", "temp_c": -9.4}]}'
    info = {}
    segs = structured_segments("e" * 32, text, info)
    assert info["structured"] == "json" and info["records"] == 2
    recs = [s for s in segs if s.source_kind == "record"]
    assert recs[0].text == "time: 2026-09-14T23:04:58; compressor: off"
    assert recs[0].location.record == "readings[0]"
    assert segs[0].text == "device: CC-400"  # top-level scalars become a header segment


def test_csv_rows_keep_header_and_line_numbers():
    text = "# export 2026-09-14\nsku,description,qty\nPR-01,Frozen prawns,1200\nSQ-02,Squid,900\n"
    segs = structured_segments("e" * 32, text, {})
    recs = [s for s in segs if s.source_kind == "record"]
    assert recs[0].text == "sku: PR-01; description: Frozen prawns; qty: 1200"
    assert recs[0].location.record == "row 1 (line 3)"


def test_prose_is_not_mistaken_for_csv():
    text = "I went home, then I slept, then I woke.\nIt was late.\nNothing else happened that night at all."
    assert structured_segments("e" * 32, text, {}) == []


# ------------------------------------------------------------------ times
def test_bare_times_found_but_not_decimals_or_date_parts():
    s = "Seen at 22:30, temp 17.9 and 18.20 kg, came by 11 pm, logged 2026-09-14T22:31:00."
    hits = find_times(s, [(d.start, d.end) for d in find_dates(s)])
    assert [h.hhmm for h in hits] == ["22:30:00", "23:00:00"]


def test_bare_times_are_anchored_to_document_date_and_flagged():
    text = "Statement dated 2026-09-14.\n\nI saw the SUV still parked outside at 22:30 when I drove past.\n\n" \
           "Who turned it off at 23:04?"
    segs = _paragraph_segments("e" * 32, text)
    out = AgentOutput(agent="t")
    rule_extract(_ev(), segs, out, set())
    timed = [e for e in out.events if e.ts and "T" in e.ts]
    assert [e.ts for e in timed] == ["2026-09-14T22:30:00"]  # the question is not an event
    assert any(fc.name == "date_from_context" for fc in timed[0].factors)


def test_time_in_sentence_with_its_own_date_is_one_precise_event():
    segs = _paragraph_segments("e" * 32, "On 2026-09-14 I closed the warehouse and left at 19:00.")
    out = AgentOutput(agent="t")
    rule_extract(_ev(), segs, out, set())
    assert [e.ts for e in out.events] == ["2026-09-14T19:00:00"]


def test_log_lines_are_split_per_line():
    text = "# controller export\n2026-09-14 18:44:12 DOOR=BAY NAME=\"Anil Joshi\" EVENT=EXIT\n" \
           "2026-09-14 22:58:05 DOOR=MAIN NAME=\"Vikram Desai\" EVENT=ENTRY\n" \
           "2026-09-14 23:04:51 DOOR=ROOM NAME=\"Vikram Desai\" EVENT=ENTRY"
    out = AgentOutput(agent="t")
    rule_extract(_ev(), _paragraph_segments("e" * 32, text), out, set())
    assert sorted(e.ts for e in out.events) == ["2026-09-14T18:44:12", "2026-09-14T22:58:05", "2026-09-14T23:04:51"]
    assert all(len(e.description) < 90 for e in out.events)


# ------------------------------------------------------------------ entities
@pytest.mark.parametrize("a,b", [("Vikram Desai's", "Vikram Desai"), ("Sub-Inspector N. Pillai", "SI N. Pillai"),
                                 ("Rohan Kapoor Surveyor", "Rohan Kapoor"), ("Mr. Anil Joshi", "Anil Joshi")])
def test_name_variants_share_a_key(a, b):
    assert norm_name(a) == norm_name(b)


def test_role_words_alone_are_not_stripped():
    assert norm_name("Security Guard") == "security guard"
    assert display_name("Vikram Desai's") == "Vikram Desai"


def test_alias_compatibility_is_conservative():
    assert _compatible(["desai"], ["vikram", "desai"])
    assert _compatible(["v.", "desai"], ["vikram", "desai"])
    assert not _compatible(["r", "desai"], ["vikram", "desai"])
    assert not _compatible(["vikram"], ["vikram", "desai"])  # first name alone is too ambiguous


# ------------------------------------------------------------------ containers
@pytest.fixture
def case_and_user():
    with session_scope() as s:
        u = User(email="c@x.io", name="C", role="investigator", password_hash=hash_password("x" * 12))
        s.add(u)
        s.flush()
        c = services.create_case(s, u, "containers")
        yield s, c, u


def test_email_attachments_become_linked_evidence(case_and_user):
    s, c, u = case_and_user
    m = EmailMessage()
    m["From"], m["To"], m["Subject"], m["Date"] = "a@x.io", "b@x.io", "note", "Mon, 14 Sep 2026 10:00:00 +0000"
    m.set_content("See attached.")
    m.add_attachment(b"Surveyor note: stock looked intact on 2026-09-15.", maintype="text", subtype="plain",
                     filename="note.txt")
    items = services.ingest_with_children(s, c, u, io.BytesIO(m.as_bytes()), "mail.eml")
    assert [i.kind for i in items] == ["email", "document"]
    child = items[1]
    assert child.meta["parent_id"] == items[0].id and child.meta["derived_from"] == "email_attachment"
    assert items[0].meta["children"][0]["label"] == child.label


def test_zip_members_extracted_and_unsafe_ones_skipped(case_and_user):
    s, c, u = case_and_user
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("docs/a.txt", "Statement one. Left at 19:00 on 2026-09-14.")
        z.writestr("../escape.txt", "path traversal attempt")
        z.writestr("bomb.txt", "0" * 3_000_000)  # compresses far beyond the allowed ratio
        z.writestr("tool.exe", b"MZ\x90\x00" + b"\x00" * 100)
    items = services.ingest_with_children(s, c, u, io.BytesIO(buf.getvalue()), "bundle.zip")
    parent = items[0]
    assert parent.kind == "archive"
    names = [i.original_filename for i in items[1:]]
    assert names == ["a.txt"]
    reasons = {x["name"]: x["reason"] for x in parent.meta["skipped_children"]}
    assert "unsafe" in reasons["../escape.txt"]
    assert "zip bomb" in reasons["bomb.txt"]
    assert "not accepted" in reasons["tool.exe"]


def test_expansion_can_be_disabled(case_and_user, isolated):
    s, c, u = case_and_user
    isolated.expand_containers = False
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "x")
    with pytest.raises(services.ServiceError):
        services.ingest_with_children(s, c, u, io.BytesIO(buf.getvalue()), "bundle.zip")


# ------------------------------------------------------------------ PDF revisions
def _two_revision_pdf(tmp_path):
    from fpdf import FPDF
    from pypdf import PdfReader, PdfWriter
    path, overlay = tmp_path / "claim.pdf", tmp_path / "overlay.pdf"
    p = FPDF()
    p.add_page()
    p.set_font("Helvetica", size=11)
    p.multi_cell(0, 8, "Claimed loss: INR 18,00,000.")
    p.output(str(path))
    o = FPDF()
    o.add_page()
    o.set_font("Helvetica", size=11)
    o.set_y(60)
    o.multi_cell(0, 8, "REVISED: Claimed loss: INR 82,00,000.")
    o.output(str(overlay))
    writer = PdfWriter(str(path), incremental=True)  # appends after the first %%EOF
    writer.pages[0].merge_page(PdfReader(str(overlay)).pages[0])
    with open(path, "ab") as fh:
        writer.write(fh)
    assert path.read_bytes().count(b"%%EOF") >= 2
    return path


def test_pdf_earlier_revision_is_recovered_and_diffed(tmp_path):
    path = _two_revision_pdf(tmp_path)
    out = AgentOutput(agent="forensic")
    _pdf_revisions(_ev(path=path), out)
    claims = " ".join(f.claim for f in out.findings)
    assert "82,00,000" in claims
    assert any(s.source_kind == "revision" and "18,00,000" in s.text for s in out.segments)
    assert all(s.seq >= 100000 for s in out.segments)


# ------------------------------------------------------------------ provenance
def test_near_duplicate_revisions_are_one_source(case_and_user):
    from sherlock.models import Job, TextSegment
    from sherlock.provenance import independence_keys
    s, c, u = case_and_user
    base = ("Statement of the shift manager. I locked the loading bay shutter in the evening and handed the "
            "keys to the owner before leaving the site. I saw the grey SUV still parked outside the warehouse "
            "at {} when I drove past on my way home. A neighbour called me later about smoke from the building "
            "and I called the owner straight away.")
    a = services.ingest(s, c, u, io.BytesIO(base.format("22:30").encode()), "v1.txt")
    b = services.ingest(s, c, u, io.BytesIO(base.format("20:30").encode()), "v2.txt")
    d = services.ingest(s, c, u, io.BytesIO(b"A completely different account of the evening by someone else."), "o.txt")
    job = Job(case_id=c.id, created_by=u.id)
    s.add(job)
    s.flush()
    for ev, txt in ((a, base.format("22:30")), (b, base.format("20:30")), (d, "A completely different account.")):
        s.add(TextSegment(case_id=c.id, evidence_id=ev.id, job_id=job.id, seq=0, text=txt, source_kind="text",
                          location={}))
    s.flush()
    keys = independence_keys(s, c.id, job.id)
    assert keys[a.id] == keys[b.id] != keys[d.id]


# ------------------------------------------------------------------ video
def test_frame_plan_keeps_scene_changes_and_budget():
    times = plan_frame_times(60, 5, 6, [12.3, 12.8, 33.0])
    assert len(times) <= 6
    assert 12.3 in times and 33.0 in times and 12.8 not in times  # < 1 s apart from 12.3
    assert times == sorted(times)
    assert plan_frame_times(0, 5, 6, []) == [0.0]
