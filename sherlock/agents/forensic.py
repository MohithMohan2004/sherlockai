"""Forensic Agent (fed by the Evidence Agent's verified hashes + extracted metadata).

Checks: exact duplicates, near-duplicate images (perceptual dHash), near-duplicate
documents (word-shingle Jaccard), metadata anomalies that MAY indicate editing
(editing software tags, modify-after-capture, impossible/future dates, PDF
incremental updates, missing camera metadata, re-encoded video), extension/content
mismatch and integrity failures.

These are indicators for a human examiner, never proof of tampering, and the
wording says so.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations

from sqlalchemy import select

from sherlock.agents.base import AgentContext, EvidenceRef
from sherlock.confidence import BASE, f
from sherlock.dates import parse_metadata_date
from sherlock.db import new_session, session_scope
from sherlock.models import EvidenceItem, TextSegment
from sherlock.schemas import AgentFinding, AgentOutput, Location, Segment

AGENT = "forensic"
EDITORS = re.compile(r"photoshop|lightroom|gimp|snapseed|pixelmator|affinity|picsart|facetune|paint\.net|"
                     r"canva|illustrator|premiere|final cut|davinci|after effects|capcut|imovie|"
                     r"filmora|ilovepdf|smallpdf|sejda|pdf-xchange|foxit phantom|acrobat", re.I)


def dhash(path) -> int | None:
    try:
        from PIL import Image
        with Image.open(path) as img:
            g = img.convert("L").resize((9, 8))
            px = list(g.get_flattened_data()) if hasattr(g, "get_flattened_data") else list(g.getdata())
        bits = 0
        for row in range(8):
            for col in range(8):
                bits = (bits << 1) | (px[row * 9 + col] > px[row * 9 + col + 1])
        return bits
    except Exception:
        return None


def _shingles(text: str, k: int = 5) -> set[int]:
    toks = re.findall(r"\w+", text.lower())
    return {hash(" ".join(toks[i:i + k])) for i in range(max(0, len(toks) - k + 1))}


def run(ctx: AgentContext) -> AgentOutput:
    out = AgentOutput(agent=AGENT)
    items = ctx.evidence()
    if ctx.upstream_status.get("evidence") != "done":
        out.warnings.append("Evidence Agent did not complete; metadata-based checks are limited")
    flags: dict[str, list[str]] = defaultdict(list)

    # 1. exact duplicates
    by_hash = defaultdict(list)
    for ev in items:
        by_hash[ev.sha256].append(ev)
    for evs in by_hash.values():
        if len(evs) > 1:
            out.findings.append(AgentFinding(
                category="duplicate",
                claim=f"{', '.join(e.label for e in evs)} are byte-for-byte identical (same SHA-256). "
                      f"They should not be treated as independent sources.",
                sources=[e.src(field="sha256") for e in evs], base=BASE["hash"],
                rationale=f"SHA-256 {evs[0].sha256}"))
            for e in evs:
                flags[e.id].append("exact_duplicate")

    # 2. near-duplicate images
    hashes = [(ev, dhash(ev.path)) for ev in items if ev.kind == "image"]
    hashes = [(ev, h) for ev, h in hashes if h is not None]
    image_hash = {ev.id: h for ev, h in hashes}
    for (a, ha), (b, hb) in combinations(hashes, 2):
        if a.sha256 == b.sha256:
            continue
        dist = bin(ha ^ hb).count("1")
        if dist <= 10:
            out.findings.append(AgentFinding(
                category="duplicate",
                claim=f"{a.label} and {b.label} are visually near-identical images (perceptual hash distance "
                      f"{dist}/64) but are different files: one may be an edited, re-compressed or resized copy.",
                sources=[a.src(), b.src()], base=BASE["heuristic_forensic"],
                factors=[f("hash_distance", 1.0 + (10 - dist) / 40, f"dHash distance {dist} (0 = identical)")],
                rationale="difference-hash comparison of 9x8 grayscale thumbnails"))

    # 3. near-duplicate documents (uses text segments produced by the Document Agent)
    with new_session() as s:
        texts = defaultdict(list)
        for seg in s.scalars(select(TextSegment).where(TextSegment.job_id == ctx.job_id,
                                                       TextSegment.source_kind.in_(("text", "record")))):
            texts[seg.evidence_id].append(seg.text)
    docs = [(ev, _shingles(" ".join(texts[ev.id]))) for ev in items if texts.get(ev.id)]
    for (a, sa), (b, sb) in combinations(docs, 2):
        if a.sha256 == b.sha256 or not sa or not sb:
            continue
        jac = len(sa & sb) / len(sa | sb)
        if jac >= 0.6:
            flags[a.id].append("near_duplicate")
            flags[b.id].append("near_duplicate")
            out.findings.append(AgentFinding(
                category="duplicate",
                claim=f"{a.label} and {b.label} share {jac:.0%} of their wording but are not identical files: "
                      f"one may be a revised version or copy of the other.",
                sources=[a.src(), b.src()], base=BASE["heuristic_forensic"],
                rationale="5-word shingle Jaccard similarity"))

    # 4. per-item metadata anomalies
    now = datetime.now(timezone.utc).isoformat()
    for ev in items:
        x = ev.meta.get("extracted") or {}
        if not x:
            continue
        if x.get("integrity_ok") is False:
            flags[ev.id].append("integrity_failure")
        if x.get("extension_mismatch"):
            flags[ev.id].append("extension_mismatch")
        _metadata_checks(ev, x, now, out, flags)
        if (x.get("eof_markers") or 0) > 1 and ev.mime == "application/pdf":
            ctx.note(f"{ev.label}: recovering earlier PDF revisions")
            try:
                _pdf_revisions(ev, out)
            except Exception as e:
                out.warnings.append(f"{ev.label}: earlier revisions could not be recovered ({type(e).__name__}: {e})")

    with session_scope() as s:
        for ev in items:
            row = s.get(EvidenceItem, ev.id)
            m = dict(row.meta or {})
            m["forensic_flags"] = sorted(set(flags.get(ev.id, [])))
            if ev.id in image_hash:
                m["dhash"] = str(image_hash[ev.id])  # reused by provenance grouping
            row.meta = m
    out.metrics["flagged_items"] = sum(1 for v in flags.values() if v)
    return out


def _add(out, ev: EvidenceRef, claim, field, rationale, flags, flag, base=None, factors=None):
    out.findings.append(AgentFinding(category="authenticity", claim=f"{ev.label}: {claim}",
                                     sources=[ev.src(field=field)], base=base or BASE["heuristic_forensic"],
                                     factors=factors or [], rationale=rationale))
    flags[ev.id].append(flag)


def _metadata_checks(ev: EvidenceRef, x: dict, now: str, out: AgentOutput, flags) -> None:
    exif = x.get("exif") or {}
    if ev.kind == "image":
        sw = str(exif.get("Software", ""))
        if EDITORS.search(sw):
            _add(out, ev, f"EXIF 'Software' tag names editing software ('{sw}'). The image may have been "
                          f"edited or re-saved after capture.", "exif.Software",
                 "editing tools often write their name into the Software tag", flags, "editing_software")
        orig, mod = exif.get("DateTimeOriginal"), exif.get("DateTime")
        if orig and mod and str(orig) != str(mod):
            o, _ = parse_metadata_date(str(orig))
            m, _ = parse_metadata_date(str(mod))
            if o and m and m > o:
                _add(out, ev, f"EXIF modification time ({mod}) is later than capture time ({orig}).",
                     "exif.DateTime", "the file was written again after it was captured", flags, "modified_after_capture")
        if x.get("format") == "JPEG" and not exif:
            out.findings.append(AgentFinding(
                category="authenticity",
                claim=f"{ev.label}: JPEG contains no EXIF metadata. Metadata may have been stripped "
                      f"(common for messaging apps / screenshots), so capture time and device cannot be checked.",
                sources=[ev.src(field="exif")], base=BASE["heuristic_forensic"],
                factors=[f("weak_indicator", 0.8, "absence of metadata is common and usually innocent")]))
        for k in ("DateTimeOriginal", "DateTime"):
            iso, _ = parse_metadata_date(str(exif.get(k, "")))
            if iso and iso > now:
                _add(out, ev, f"EXIF {k} ({exif[k]}) is in the future relative to analysis time.",
                     f"exif.{k}", "device clock wrong or metadata altered", flags, "future_date")
    pdf = x.get("pdf_info") or {}
    if pdf:
        c, _ = parse_metadata_date(pdf.get("CreationDate", ""))
        m, _ = parse_metadata_date(pdf.get("ModDate", ""))
        if c and m and m < c:
            _add(out, ev, f"PDF modification date ({pdf.get('ModDate')}) is earlier than its creation date "
                          f"({pdf.get('CreationDate')}).", "pdf_info.ModDate",
                 "internally inconsistent metadata", flags, "inconsistent_dates")
        prod = f"{pdf.get('Producer', '')} {pdf.get('Creator', '')}"
        if EDITORS.search(prod):
            _add(out, ev, f"PDF metadata names editing software ('{prod.strip()}').", "pdf_info.Producer",
                 "document passed through a PDF editor", flags, "editing_software",
                 factors=[f("weak_indicator", 0.85, "many legitimate workflows use these tools")])
    if (x.get("eof_markers") or 0) > 1:
        _add(out, ev, f"PDF has {x['eof_markers']} end-of-file markers, meaning it was saved incrementally "
                      f"(content appended after the original version). Earlier revisions may be recoverable.",
             "pdf.%%EOF", "incremental updates leave the previous revision in the file", flags, "incremental_update")
    if x.get("has_javascript"):
        _add(out, ev, "PDF contains JavaScript. It was not executed.", "pdf.JavaScript",
             "active content in evidence files is unusual", flags, "active_content")
    dc = x.get("docx_core") or {}
    if dc.get("created") and dc.get("modified") and dc["modified"] < dc["created"]:
        _add(out, ev, f"DOCX modified time ({dc['modified']}) precedes its created time ({dc['created']}).",
             "docx_core.modified", "internally inconsistent metadata", flags, "inconsistent_dates")
    fmt_tags = ((x.get("ffprobe") or {}).get("format") or {}).get("tags") or {}
    enc = str(fmt_tags.get("encoder", "")) + " " + str(fmt_tags.get("handler_name", ""))
    if ev.kind == "video":
        if EDITORS.search(enc):
            _add(out, ev, f"Video container names editing software ('{enc.strip()}').",
                 "ffprobe.format.tags.encoder", "video passed through an editor", flags, "editing_software")
        elif re.search(r"\bLavf|libav|ffmpeg|handbrake", enc, re.I):
            _add(out, ev, f"Video was (re-)encoded with a general-purpose encoder ('{enc.strip()}'), so it is "
                          f"likely not the camera's original file.", "ffprobe.format.tags.encoder",
                 "camera originals normally carry the device's own encoder tag", flags, "re_encoded",
                 factors=[f("weak_indicator", 0.85, "exports/conversions are common and often innocent")])
        ct = fmt_tags.get("creation_time")
        iso, _ = parse_metadata_date(str(ct or ""))
        if iso and iso > now:
            _add(out, ev, f"Container creation_time ({ct}) is in the future.", "ffprobe.format.tags.creation_time",
                 "device clock wrong or metadata altered", flags, "future_date")


REVISION_SEQ_BASE = 100000  # recovered-revision segments get their own seq range (no clash with live text)


def _page_lines(reader) -> list[list[str]]:
    out = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        out.append([ln.strip() for ln in txt.splitlines() if ln.strip()])
    return out


def _pdf_revisions(ev: EvidenceRef, out: AgentOutput, max_revisions: int = 10) -> None:
    """An incrementally saved PDF still contains every earlier version: the bytes up to each
    %%EOF are a complete, older PDF. Rebuild each one (in memory; the original is never changed),
    extract its text and report lines that were added, removed or changed in the final version.
    The earlier text is stored as 'revision' segments so it can be searched and cited."""
    import difflib
    import io

    from pypdf import PdfReader
    raw = ev.path.read_bytes()
    ends = [m.end() for m in re.finditer(rb"%%EOF", raw)]
    if len(ends) < 2:
        return
    final = _page_lines(PdfReader(io.BytesIO(raw)))
    seq = REVISION_SEQ_BASE
    changes_total = 0
    for rno, end in enumerate(ends[:-1][:max_revisions], start=1):
        try:
            old = _page_lines(PdfReader(io.BytesIO(raw[:end])))
        except Exception as e:
            out.warnings.append(f"{ev.label}: revision {rno} unreadable ({type(e).__name__})")
            continue
        label = f"revision {rno} of {len(ends)}"
        for pno, lines in enumerate(old, start=1):
            if lines:
                text = "\n".join(lines)
                out.segments.append(Segment(evidence_id=ev.id, seq=seq, text=text, source_kind="revision",
                                            location=Location(page=pno, record=label, segment_seq=seq)))
                seq += 1
        for pno in range(1, max(len(old), len(final)) + 1):
            a = old[pno - 1] if pno <= len(old) else []
            b = final[pno - 1] if pno <= len(final) else []
            sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "equal":
                    continue
                before, after = " / ".join(a[i1:i2])[:300], " / ".join(b[j1:j2])[:300]
                if op == "insert":
                    claim = f"text added after {label}: \"{after}\""
                elif op == "delete":
                    claim = f"text present in {label} was removed from the final version: \"{before}\""
                else:
                    claim = f"{label} read \"{before}\"; the final version reads \"{after}\""
                changes_total += 1
                if changes_total > 40:
                    break
                quote = (b[j1] if j2 > j1 else "")[:500]
                _src = ev.src(page=pno, quote=quote) if quote else ev.src(page=pno, record=label)
                out.findings.append(AgentFinding(
                    category="authenticity", claim=f"{ev.label} page {pno}: {claim}",
                    sources=[_src], base=BASE["metadata"],
                    factors=[f("revision_diff", 1.0, "text compared between the recovered earlier revision "
                                                      "and the final version of the same file")],
                    rationale="Recovered from the PDF's incremental-update history. A later revision changing "
                              "content (amounts, dates, names) is worth examining; it is not proof of fraud: "
                              "forms are legitimately amended."))
    out.metrics[f"{ev.label}_revisions"] = len(ends)
    out.metrics[f"{ev.label}_revision_changes"] = changes_total
