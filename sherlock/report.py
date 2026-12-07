"""Investigation Report builder.

Rules enforced here:
* Only findings with valid citations appear; each is shown with confidence, the
  factors that explain it, its status, the reviewer decision and clickable
  evidence links (page / timestamp / region / character range).
* "Unverified" findings are listed separately and labelled as such.
* Reviewer-rejected findings are excluded (counted). Reviewer edits are shown,
  with the original machine text kept for transparency.
* The executive summary may only reference findings by id; any sentence without a
  valid reference is dropped (LLM) or the summary is templated (no LLM).
* No verdicts: the report presents findings, evidence and uncertainty.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from urllib.parse import urlencode

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sherlock.config import get_settings
from sherlock.confidence import explain
from sherlock.llm import LLMRefusal, get_llm, wrap_untrusted
from sherlock.models import (AgentRun, Case, EvidenceItem, Finding, Job, Relationship, Report, Entity,
                             TimelineEvent)
from sherlock.schemas import Location
from sherlock.store import citations_for

DISCLAIMER = ("This report was produced with automated analysis to assist a human investigator. It presents "
              "observations extracted from the evidence, their sources and their uncertainty. It does not "
              "establish facts, intent, guilt or identity, and it must be reviewed by a qualified person "
              "before any decision is made. Confidence scores are explainable heuristic estimates, not "
              "statistical probabilities.")
CONTENT = {"statement", "visual", "metadata"}
FORENSIC = {"authenticity", "duplicate", "security", "integrity"}


def evidence_link(case_id: str, evidence_id: str, loc: dict) -> str:
    q = {}
    for k_in, k_out in (("page", "page"), ("timestamp_s", "t"), ("char_start", "cs"), ("char_end", "ce"),
                        ("segment_seq", "seg"), ("paragraph", "para"), ("field", "field"), ("record", "rec")):
        if loc.get(k_in) is not None:
            q[k_out] = loc[k_in]
    if loc.get("bbox"):
        q["bbox"] = ",".join(f"{v:.4f}" for v in loc["bbox"])
    base = get_settings().base_url.rstrip("/")
    return f"{base}/#/case/{case_id}/evidence/{evidence_id}" + (f"?{urlencode(q)}" if q else "")


def _cite_dicts(case_id, cits, evs) -> list[dict]:
    out = []
    for c in cits:
        ev = evs.get(c.evidence_id)
        if not ev:
            continue
        out.append({"evidence_id": ev.id, "evidence_label": ev.label, "filename": ev.original_filename,
                    "location": c.location, "location_text": Location.describe(c.location or {}),
                    "quote": (c.quote or "")[:500], "agent": c.agent,
                    "link": evidence_link(case_id, ev.id, c.location or {})})
    return out


def finding_dict(case_id, fd: Finding, cits, evs) -> dict:
    base = next((x["multiplier"] for x in fd.confidence_factors if x["name"] == "base_prior"), 1.0)
    others = [x for x in fd.confidence_factors if x["name"] != "base_prior"]
    return {"id": fd.id, "label": fd.label or fd.id[:8], "category": fd.category, "agent": fd.agent,
            "claim": fd.edited_claim if fd.review_status == "edited" and fd.edited_claim else fd.claim,
            "original_claim": fd.claim if fd.review_status == "edited" else None,
            "confidence": fd.confidence, "confidence_explanation": explain(base, others),
            "factors": fd.confidence_factors, "status": fd.status, "critic_note": fd.critic_note,
            "review_status": fd.review_status, "review_note": fd.review_note, "rationale": fd.rationale,
            "citations": _cite_dicts(case_id, cits, evs)}


def _collapse(items: list[dict]) -> list[dict]:
    """Merge findings with the same category and wording (e.g. from byte-identical copies)
    into one entry carrying all citations."""
    out, seen = [], {}
    for d in items:
        k = (d["category"], " ".join(d["claim"].lower().split()))
        if k in seen:
            tgt = seen[k]
            tgt["citations"] += d["citations"]
            tgt["merged_labels"].append(d["label"])
            tgt["confidence"] = max(tgt["confidence"], d["confidence"])
            continue
        d = dict(d, merged_labels=[])
        seen[k] = d
        out.append(d)
    return out


def _group_timeline(events: list[dict]) -> list[dict]:
    """One row per corroboration group, citing every source that reports it."""
    out, by_group = [], {}
    for e in events:
        g = e["group_id"]
        if g and g in by_group:
            tgt = by_group[g]
            tgt["citations"] += e["citations"]
            tgt["flags"] = sorted(set(tgt["flags"]) | set(e["flags"]))
            tgt["confidence"] = max(tgt["confidence"], e["confidence"])
            tgt["also_reported_as"].append(e["description"][:200])
            continue
        e = dict(e, also_reported_as=[])
        if g:
            by_group[g] = e
        out.append(e)
    for e in out:
        e["independent_sources"] = len({c["evidence_id"] for c in e["citations"]})
    return out


class XSentence(BaseModel):
    text: str
    finding_labels: list[str]


class XSummary(BaseModel):
    sentences: list[XSentence]


def _summary(key: list[dict], conflicts: list[dict], forensic: list[dict], stats: dict, question: str) -> dict:
    labels = {d["label"] for d in key + conflicts + forensic}
    llm = get_llm()
    if llm is not None and key:
        listing = "\n".join(f"[{d['label']}] ({d['category']}, conf {d['confidence']:.2f}) {d['claim'][:300]}"
                            for d in (key + conflicts + forensic)[:150])
        try:
            res: XSummary = llm.parse(
                "Write a neutral executive summary (3-8 sentences) of investigation findings for a human "
                "investigator. Every sentence MUST reference the finding ids it is based on (e.g. F-003) in "
                "finding_labels and must not add any fact that is not in those findings. Mention uncertainty and "
                "conflicts. Never state or imply guilt, intent or identity; do not recommend action against anyone.",
                [llm.text_block((f"Investigator's question: {question}\n\n" if question else "")
                                + wrap_untrusted("findings", listing, note="derived from evidence"))],
                XSummary, max_tokens=4000)
            kept = [{"text": x.text, "cites": [lb for lb in x.finding_labels if lb in labels]}
                    for x in res.sentences]
            kept = [x for x in kept if x["cites"]]
            dropped = len(res.sentences) - len(kept)
            if kept:
                return {"method": "llm", "sentences": kept, "dropped_uncited_sentences": dropped}
        except (LLMRefusal, Exception):
            pass
    sents = [{"text": f"{stats['evidence']} evidence item(s) were analysed. {stats['supported']} finding(s) are "
                      f"supported by cited evidence, {stats['unverified']} are unverified and "
                      f"{stats['timeline_conflicts']} timeline conflict(s) were detected. This summary is "
                      f"templated (no language model was used).", "cites": []}]
    for d in conflicts[:3]:
        sents.append({"text": d["claim"][:300], "cites": [d["label"]]})
    flagged = [d for d in forensic if d["category"] in ("authenticity", "duplicate", "integrity")]
    if flagged:
        sents.append({"text": f"{len(flagged)} forensic/authenticity indicator(s) were raised; findings resting on "
                              f"flagged files are down-weighted.", "cites": [d["label"] for d in flagged[:8]]})
    sec = [d for d in forensic if d["category"] == "security"]
    if sec:
        sents.append({"text": "Some evidence contains text addressed to automated systems; it was treated as "
                              "content and not followed.", "cites": [d["label"] for d in sec[:5]]})
    ranked = sorted(key, key=lambda d: (-len({c["evidence_id"] for c in d["citations"]}), -d["confidence"]))
    for d in ranked[:4]:
        sents.append({"text": "Source states: " + d["claim"][:300], "cites": [d["label"]]})
    return {"method": "template", "sentences": sents, "dropped_uncited_sentences": 0}


def build_report(s: Session, case_id: str, job_id: str, created_by: str | None = None) -> Report:
    case = s.get(Case, case_id)
    job = s.get(Job, job_id)
    evs = {e.id: e for e in s.scalars(select(EvidenceItem).where(EvidenceItem.case_id == case_id))}
    findings = s.scalars(select(Finding).where(Finding.job_id == job_id).order_by(Finding.label)).all()
    fc = citations_for(s, "finding", [x.id for x in findings])
    usable = [x for x in findings if fc.get(x.id) and x.status != "rejected" and x.review_status != "rejected"]

    def accepted(x):  # supported by critic, or explicitly approved/edited by a human reviewer
        return x.status == "supported" or x.review_status in ("approved", "edited")

    key = [finding_dict(case_id, x, fc[x.id], evs) for x in usable if x.category in CONTENT and accepted(x)]
    forensic = [finding_dict(case_id, x, fc[x.id], evs) for x in usable
                if x.category in FORENSIC and accepted(x)
                and not (x.category == "integrity" and "does NOT" not in x.claim)]
    conflicts = [finding_dict(case_id, x, fc[x.id], evs) for x in usable
                 if x.category in ("timeline_conflict", "contradiction") and accepted(x)]
    unverified = [finding_dict(case_id, x, fc[x.id], evs) for x in usable if not accepted(x)]
    key, unverified = _collapse(key), _collapse(unverified)
    key.sort(key=lambda d: -d["confidence"])

    events = s.scalars(select(TimelineEvent).where(TimelineEvent.job_id == job_id)).all()
    ec = citations_for(s, "event", [e.id for e in events])
    timeline = [{"id": e.id, "ts": e.ts, "when_text": e.when_text, "precision": e.precision,
                 "description": e.description, "origin": e.origin, "confidence": e.confidence,
                 "group_id": e.group_id, "flags": e.flags, "agent": e.agent,
                 "citations": _cite_dicts(case_id, ec.get(e.id, []), evs)}
                for e in sorted(events, key=lambda e: (e.ts is None, e.ts or "", e.when_text)) if ec.get(e.id)]
    timeline = _group_timeline(timeline)

    ents = {e.id: e for e in s.scalars(select(Entity).where(Entity.job_id == job_id))}
    entc = citations_for(s, "entity", list(ents))
    entities = sorted([{"id": e.id, "name": e.name, "type": e.type, "aliases": e.aliases,
                        "mentions": len(entc.get(e.id, [])), "confidence": e.confidence,
                        "sources": sorted({evs[c.evidence_id].label for c in entc.get(e.id, []) if c.evidence_id in evs})}
                       for e in ents.values() if entc.get(e.id)], key=lambda d: -d["mentions"])[:100]
    rels = s.scalars(select(Relationship).where(Relationship.job_id == job_id)).all()
    rc = citations_for(s, "relationship", [r.id for r in rels])
    relationships = sorted([{"id": r.id, "src": ents[r.src_id].name, "dst": ents[r.dst_id].name, "label": r.label,
                             "kind": r.kind, "confidence": r.confidence, "weight": r.weight, "rationale": r.rationale,
                             "citations": _cite_dicts(case_id, rc.get(r.id, [])[:6], evs)}
                            for r in rels if r.src_id in ents and r.dst_id in ents and rc.get(r.id)],
                           key=lambda d: (d["kind"] != "explicit", -d["confidence"]))[:150]

    runs = s.scalars(select(AgentRun).where(AgentRun.job_id == job_id)).all()
    limitations = []
    caps = job.capabilities or {}
    if not caps.get("llm"):
        limitations.append("No LLM configured: extraction used rule-based heuristics; images/video frames were not "
                           "visually analysed and no summary was generated by a model.")
    else:
        limitations.append(f"Language model used: {caps.get('llm')} ({caps.get('llm_model')}). Model outputs were "
                           f"accepted only where their quotes were found verbatim in the evidence.")
        if caps.get("external_llm_host"):
            limitations.append(f"Evidence content was sent to an external service ({caps['external_llm_host']}) "
                               f"for analysis.")
        if not caps.get("vision_llm"):
            limitations.append("No vision model configured: images and video frames were not visually analysed.")
    if not (caps.get("ocr_tesseract") or caps.get("ocr_llm")):
        limitations.append("No OCR engine: text inside scanned pages and images was not read.")
    if not caps.get("asr_whisper"):
        limitations.append("No speech recognition: audio tracks were not transcribed.")
    if not caps.get("malware_scan"):
        limitations.append("Uploads were not malware-scanned (no scanner configured).")
    for r in runs:
        if r.status == "skipped":
            continue
        if r.status == "failed":
            limitations.append(f"{r.agent} agent {r.status}: {r.error[:300]}")
        for w in (r.summary or {}).get("warnings", [])[:20]:
            limitations.append(f"{r.agent}: {w}")

    stats = {"evidence": len(evs), "findings_total": len(findings),
             "supported": sum(1 for x in findings if x.status == "supported"),
             "unverified": sum(1 for x in findings if x.status == "unverified"),
             "rejected_by_critic": sum(1 for x in findings if x.status == "rejected"),
             "rejected_by_reviewer": sum(1 for x in findings if x.review_status == "rejected"),
             "approved_by_reviewer": sum(1 for x in findings if x.review_status in ("approved", "edited")),
             "timeline_events": len(timeline), "timeline_conflicts": len(conflicts),
             "entities": len(entities), "relationships": len(relationships)}
    evidence = [{"id": e.id, "label": e.label, "filename": e.original_filename, "sha256": e.sha256, "kind": e.kind,
                 "mime": e.mime, "size": e.size, "uploaded_at": e.uploaded_at.isoformat(),
                 "scan_status": e.scan_status, "flags": (e.meta or {}).get("forensic_flags", []),
                 "integrity_ok": ((e.meta or {}).get("extracted") or {}).get("integrity_ok"),
                 "link": evidence_link(case_id, e.id, {})} for e in sorted(evs.values(), key=lambda e: e.label)]

    version = (s.scalar(select(func.max(Report.version)).where(Report.case_id == case_id)) or 0) + 1
    content = {
        "title": f"Investigation Report: {case.title}", "version": version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "case": {"id": case.id, "title": case.title, "description": case.description, "question": case.question},
        "job": {"id": job.id, "finished_at": job.finished_at.isoformat() if job.finished_at else None,
                "capabilities": caps},
        "disclaimer": DISCLAIMER, "stats": stats,
        "summary": _summary(key, conflicts, forensic, stats, case.question),
        "evidence": evidence, "key_findings": key, "forensic": forensic, "timeline": timeline,
        "timeline_conflicts": conflicts, "entities": entities, "relationships": relationships,
        "unverified": unverified, "limitations": limitations,
        "methodology": ("Evidence is stored immutably and hashed (SHA-256) on upload. Agents: Evidence (integrity, "
                        "type, metadata) -> Forensic; Document (text, entities, claims, events) -> Timeline; "
                        "Video/Image (frames, objects, people without identification, OCR, transcripts) -> "
                        "Relationship. A critic re-verifies every finding's source, quote and location before "
                        "this report. Confidence = method prior x named factors (see each finding)."),
    }
    body = json.dumps(content, sort_keys=True, default=str)
    rep = Report(case_id=case_id, job_id=job_id, version=version, created_by=created_by, content=content,
                 content_sha256=hashlib.sha256(body.encode()).hexdigest())
    s.add(rep)
    s.flush()
    return rep
