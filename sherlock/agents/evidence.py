"""Evidence Agent: integrity re-verification, content-type classification,
metadata extraction (EXIF, PDF info, DOCX core props, ffprobe, email headers).

Feeds the Forensic Agent via the `meta.extracted` field on each evidence item.
"""
from __future__ import annotations

from pathlib import Path

from sherlock import storage
from sherlock.agents.base import AgentContext, EvidenceRef
from sherlock.agents.textanalysis import ORG_SUFFIX
from sherlock.confidence import BASE, f
from sherlock.dates import parse_metadata_date
from sherlock.db import session_scope
from sherlock.extractors import extract_metadata
from sherlock.filetypes import extension_matches, sniff
from sherlock.models import EvidenceItem
from sherlock.schemas import AgentEntity, AgentEvent, AgentFinding, AgentOutput

AGENT = "evidence"

# metadata date fields -> human description
DATE_FIELDS = [
    ("exif.DateTimeOriginal", "Capture time recorded in image EXIF (DateTimeOriginal)"),
    ("exif.DateTime", "Last-modified time recorded in image EXIF (DateTime)"),
    ("pdf_info.CreationDate", "PDF creation date recorded in document metadata"),
    ("pdf_info.ModDate", "PDF modification date recorded in document metadata"),
    ("docx_core.created", "DOCX creation date recorded in document properties"),
    ("docx_core.modified", "DOCX modification date recorded in document properties"),
    ("ffprobe.format.tags.creation_time", "Media creation time recorded in container metadata"),
    ("headers.Date", "Date header of the email"),
]


def _get(meta: dict, dotted: str):
    cur = meta
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def run(ctx: AgentContext) -> AgentOutput:
    out = AgentOutput(agent=AGENT)
    items = ctx.evidence()
    ctx.set_total(len(items), f"checking {len(items)} file(s)")
    for ev in items:
        ctx.note(f"{ev.label} {ev.filename}: hash, type and metadata")
        try:
            _process(ev, out)
        except Exception as e:  # one bad file must not stop the agent
            out.warnings.append(f"{ev.label}: {type(e).__name__}: {e}")
        ctx.advance()
    out.metrics["items"] = len(items)
    return out


def _process(ev: EvidenceRef, out: AgentOutput) -> None:
    path: Path = ev.path
    # 1. Integrity: stored original must still match the hash recorded at upload.
    actual = storage.sha256_file(path)
    intact = actual == ev.sha256
    out.findings.append(AgentFinding(
        category="integrity",
        claim=(f"{ev.label} ({ev.filename}): stored original matches the SHA-256 recorded at upload."
               if intact else
               f"{ev.label} ({ev.filename}): stored original does NOT match the SHA-256 recorded at upload."),
        sources=[ev.src(field="sha256")], base=BASE["hash"],
        rationale=f"recorded {ev.sha256}, recomputed {actual}"))

    # 2. Content type vs. declared extension
    mime_now = sniff(path)
    ext = Path(ev.filename).suffix.lower()
    mismatch = not extension_matches(mime_now, ext)
    if mismatch:
        out.findings.append(AgentFinding(
            category="authenticity",
            claim=f"{ev.label}: file extension '{ext}' does not match its actual content type ({mime_now}).",
            sources=[ev.src(field="content_type")], base=BASE["hash"],
            rationale="Type detected from file signature bytes, not from the name. A mismatch can be "
                      "innocent (renamed file) or an attempt to disguise content."))

    # 3. Metadata
    meta, warns = extract_metadata(mime_now, ev.kind, path)
    out.warnings += [f"{ev.label}: {w}" for w in warns]
    extracted = {"mime_verified": mime_now, "extension": ext, "extension_mismatch": mismatch,
                 "integrity_ok": intact, **meta}
    with session_scope() as s:
        row = s.get(EvidenceItem, ev.id)
        m = dict(row.meta or {})
        m["extracted"] = extracted
        row.meta = m

    # 4. Metadata timestamps become timeline events (origin=metadata)
    for field, desc in DATE_FIELDS:
        val = _get(meta, field)
        if not val:
            continue
        iso, prec = parse_metadata_date(str(val))
        if not iso:
            continue
        out.events.append(AgentEvent(
            when_text=str(val)[:100], ts=iso, precision=prec, origin="metadata",
            description=f"{desc} for {ev.label} ({ev.filename})",
            sources=[ev.src(field=field, quote=str(val))], base=BASE["metadata"],
            factors=[f("metadata_editable", 0.9, "file metadata can be altered; records what the file "
                                                 "claims, not necessarily when it happened")]))

    # 5. Authors / devices are entities (with metadata-field locations)
    for field, etype in (("pdf_info.Author", "person"), ("docx_core.author", "person"),
                         ("docx_core.last_modified_by", "person"), ("exif.Model", "device")):
        val = _get(meta, field)
        if val and str(val).strip():
            name = str(val).strip()
            if field == "exif.Model" and _get(meta, "exif.Make"):
                make = str(_get(meta, "exif.Make")).strip()
                name = name if name.lower().startswith(make.lower()) else f"{make} {name}"
            if etype == "person" and ORG_SUFFIX.search(name):
                etype = "organization"
            out.entities.append(AgentEntity(name=name[:200], type=etype, base=BASE["metadata"],
                                            sources=[ev.src(field=field, quote=str(val))]))
    gps = meta.get("gps")
    if gps:
        out.findings.append(AgentFinding(
            category="metadata",
            claim=f"{ev.label}: EXIF GPS position recorded as {gps['lat']}, {gps['lon']}.",
            sources=[ev.src(field="exif.GPS")], base=BASE["metadata"],
            factors=[f("metadata_editable", 0.9, "GPS tags can be edited or spoofed")]))
