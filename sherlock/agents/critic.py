"""Critic (verification gate) - runs after all analysis agents, before the report.

For every finding it re-checks, independently of the agent that produced it:
  1. Source exists: at least one citation pointing at evidence in this case.
     None -> status "rejected" (never shown as fact).
  2. Grounding: every quoted text is re-located verbatim in the stored text
     segments of the cited evidence. Missing -> strong penalty.
  3. Location precision: citations without a location are penalised.
  4. Source authenticity: findings resting on evidence that the Forensic Agent
     flagged are down-weighted (the flag is named in the explanation).
  5. Corroboration: near-identical statements from independent files (different
     SHA-256) raise confidence; byte-identical copies do NOT count.
Final status: "supported" (>= threshold) or "unverified" (< threshold).
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

from sqlalchemy import select

from sherlock.agents.base import AgentContext
from sherlock.agents.textanalysis import locate
from sherlock.config import get_settings
from sherlock.confidence import combine, f
from sherlock.db import session_scope
from sherlock.models import Citation, EvidenceItem, Finding, TextSegment
from sherlock.provenance import independence_keys
from sherlock.schemas import Location, Segment

AGENT = "critic"
SERIOUS_FLAGS = {"integrity_failure", "editing_software", "modified_after_capture", "inconsistent_dates",
                 "incremental_update", "future_date"}
CONTENT_CATEGORIES = {"statement", "visual", "metadata"}


def _words(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", t.lower())) - {"the", "a", "an", "and", "of", "to", "on", "at", "in"}


def run(ctx: AgentContext) -> dict:
    threshold = get_settings().min_confidence
    stats = defaultdict(int)
    with session_scope() as s:
        evs = {e.id: e for e in s.scalars(select(EvidenceItem).where(EvidenceItem.case_id == ctx.case_id))}
        findings = s.scalars(select(Finding).where(Finding.job_id == ctx.job_id)).all()
        # Stable, human-readable labels assigned once all agents are done (parallel
        # agents cannot number them safely).
        order = {a: i for i, a in enumerate(["evidence", "document", "media", "forensic", "timeline",
                                             "relationship"])}
        findings = sorted(findings, key=lambda x: (order.get(x.agent, 99), x.created_at, x.id))
        for i, fd in enumerate(findings, start=1):
            fd.label = f"F-{i:03d}"
        cites = defaultdict(list)
        for c in s.scalars(select(Citation).where(Citation.case_id == ctx.case_id, Citation.owner_type == "finding")):
            cites[c.owner_id].append(c)
        segs = defaultdict(list)
        for g in s.scalars(select(TextSegment).where(TextSegment.job_id == ctx.job_id)):
            segs[g.evidence_id].append(Segment(evidence_id=g.evidence_id, seq=g.seq, text=g.text,
                                               source_kind=g.source_kind, location=Location(**g.location)))

        # corroboration across independent sources (statements only)
        prov = independence_keys(s, ctx.case_id, ctx.job_id)
        stmt = [x for x in findings if x.category == "statement" and cites.get(x.id)]
        words = {x.id: _words(x.claim) for x in stmt}
        support = defaultdict(set)
        for a, b in combinations(stmt, 2):
            ha = {prov.get(c.evidence_id, c.evidence_id) for c in cites[a.id] if c.evidence_id in evs}
            hb = {prov.get(c.evidence_id, c.evidence_id) for c in cites[b.id] if c.evidence_id in evs}
            if ha & hb:
                continue
            wa, wb = words[a.id], words[b.id]
            if wa and wb and len(wa & wb) / len(wa | wb) >= 0.7:
                support[a.id] |= hb
                support[b.id] |= ha

        for fd in findings:
            factors = list(fd.confidence_factors or [])
            names = {x["name"] for x in factors}
            notes = []
            cs = [c for c in cites.get(fd.id, []) if c.evidence_id in evs]
            if not cs:
                fd.status, fd.critic_note = "rejected", "no valid source citation"
                stats["rejected"] += 1
                continue
            # grounding
            for c in cs:
                loc = c.location or {}
                if c.quote and not loc.get("field") and segs.get(c.evidence_id) and "quote_not_found" not in names:
                    if locate(c.quote, segs[c.evidence_id]) is None:
                        factors.append(f("quote_not_found", 0.3, "quoted text not found in the cited source").model_dump())
                        names.add("quote_not_found")
                        notes.append("quote not found in source")
            if all(not (c.location or {}) for c in cs) and "no_location" not in names:
                factors.append(f("no_location", 0.9, "citation has no precise location").model_dump())
                notes.append("no precise location")
            # source authenticity
            if fd.category in CONTENT_CATEGORIES:
                fl = sorted({x for c in cs for x in (evs[c.evidence_id].meta or {}).get("forensic_flags", [])}
                            & SERIOUS_FLAGS)
                if fl and "source_flagged" not in names:
                    factors.append(f("source_flagged", 0.85, "cited file has forensic flags: " + ", ".join(fl)).model_dump())
                    notes.append("source has forensic flags")
            # corroboration
            n_ind = len(support.get(fd.id, ()))
            if n_ind and "corroborated" not in names:
                factors.append(f("corroborated", min(1.3, 1 + 0.1 * n_ind),
                                 f"similar statement found in {n_ind} other independent file(s)").model_dump())
                notes.append(f"corroborated by {n_ind} independent file(s)")
            fd.confidence_factors = factors
            fd.confidence = combine(1.0, [f(x["name"], x["multiplier"], x["reason"]) for x in factors])
            fd.status = "supported" if fd.confidence >= threshold else "unverified"
            if fd.status == "unverified":
                notes.append(f"confidence {fd.confidence:.2f} below {threshold}")
            fd.critic_note = "; ".join(notes) or "source and location verified"
            stats[fd.status] += 1
        conf = {fd.id: fd.confidence for fd in findings}
        for fid, cs in cites.items():
            for c in cs:
                if fid in conf:
                    c.confidence = conf[fid]  # keep provenance rows in sync with the final score
    return dict(stats)
