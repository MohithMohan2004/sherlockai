"""Persistence of agent outputs into the shared Evidence / Knowledge-Graph store.

All agents return an AgentOutput; the orchestrator calls `persist()` which writes
segments, findings, entities, relationships and events, each with citations
(evidence id, location, agent, confidence, created_at).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from sherlock import search
from sherlock.confidence import combine
from sherlock.models import (Citation, Entity, EvidenceItem, Finding, Relationship, Review, TextSegment,
                             TimelineEvent)
from sherlock.schemas import AgentOutput, SourceRef

_lock = threading.Lock()  # serialises writes from parallel agents (SQLite single writer)
TITLES = re.compile(r"^(?:(?:mr|mrs|ms|miss|dr|prof|officer|det|detective|sgt|sergeant|sir|madam|shri|smt|"
                    r"sub-inspector|sub inspector|inspector|insp|asi|si|constable|head constable|hc|pc|"
                    r"superintendent|supt|captain|capt|lt|lieutenant|commissioner|agent|judge|justice)\.?\s+)+", re.I)
ROLE_SUFFIX = re.compile(r"\s+(surveyor|manager|guard|driver|owner|clerk|officer|director|accountant|supervisor|"
                         r"technician|cashier|engineer|secretary|witness|complainant|accused|victim)$", re.I)
POSSESSIVE = re.compile(r"(?:'s|’s|s'|s’)$", re.I)


def display_name(name: str) -> str:
    """Name as shown: possessive ending removed ("Vikram Desai's" -> "Vikram Desai")."""
    n = re.sub(r"\s+", " ", name.strip())
    return POSSESSIVE.sub(lambda m: "s" if m.group(0).lower().startswith("s") else "", n) if \
        re.search(r"[A-Za-z](?:'s|’s)$", n) else n


def norm_name(name: str) -> str:
    """Key used to merge mentions of the same entity: lower case, no titles/ranks, no trailing
    job title, no possessive. 'SI N. Pillai' and 'Sub-Inspector N. Pillai' -> 'n pillai'."""
    n = TITLES.sub("", display_name(name))
    if len(n.split()) >= 3:  # "Rohan Kapoor Surveyor"; never "Security Guard" -> "Security"
        n = ROLE_SUFFIX.sub("", n)
    n = re.sub(r"[^\w\s&'-]", " ", n.lower())
    return re.sub(r"\s+", " ", n).strip()


def fingerprint(agent: str, category: str, claim: str, sources: list[SourceRef]) -> str:
    key = json.dumps([agent, category, re.sub(r"\s+", " ", claim.strip().lower()),
                      sorted(json.dumps([x.evidence_id, x.location.compact()], sort_keys=True) for x in sources)])
    return hashlib.sha256(key.encode()).hexdigest()


def clear_case(s: Session, case_id: str) -> None:
    """Remove derived data before a fresh analysis run. Reviews are kept (keyed by
    fingerprint) and re-applied to matching findings. Reports are kept as history."""
    for model in (Citation, Relationship, TimelineEvent, Finding, Entity, TextSegment):
        s.execute(delete(model).where(model.case_id == case_id))
    search.clear_index(s, case_id)


def _cite(s: Session, case_id: str, owner_type: str, owner_id: str, src: SourceRef, agent: str, conf: float):
    s.add(Citation(case_id=case_id, owner_type=owner_type, owner_id=owner_id, evidence_id=src.evidence_id,
                   location=src.location.compact(), quote=src.quote[:2000], agent=agent, confidence=conf))


def _entity(s: Session, case_id: str, job_id: str, name: str, etype: str, conf: float) -> Entity:
    n = norm_name(name)
    q = select(Entity).where(Entity.case_id == case_id, Entity.job_id == job_id, Entity.norm_name == n)
    candidates = s.scalars(q).all()
    ent = next((e for e in candidates if e.type == etype), None) or \
        next((e for e in candidates if "other" in (e.type, etype)), None)
    if ent is None:
        ent = Entity(case_id=case_id, job_id=job_id, name=display_name(name), norm_name=n, type=etype, confidence=conf)
        s.add(ent)
        s.flush()
    else:
        if ent.type == "other" and etype != "other":
            ent.type = etype
        shown = display_name(name)
        if shown != ent.name and shown not in (ent.aliases or []):
            ent.aliases = list(ent.aliases or []) + [shown]
        ent.confidence = max(ent.confidence, conf)
    return ent


def apply_review(f: Finding, r: Review | None) -> None:
    if r is None or r.action == "reset":
        f.review_status, f.edited_claim, f.review_note = "pending", "", ""
        return
    f.review_status = {"approve": "approved", "reject": "rejected", "edit": "edited"}[r.action]
    f.edited_claim = r.edited_claim if r.action == "edit" else ""
    f.review_note = r.note


def latest_review(s: Session, case_id: str, fp: str) -> Review | None:
    return s.scalars(select(Review).where(Review.case_id == case_id, Review.fingerprint == fp)
                     .order_by(Review.created_at.desc()).limit(1)).first()


def persist(s: Session, case_id: str, job_id: str, out: AgentOutput) -> dict:
    valid_ev = set(s.scalars(select(EvidenceItem.id).where(EvidenceItem.case_id == case_id)))
    rows = [TextSegment(case_id=case_id, evidence_id=g.evidence_id, job_id=job_id, seq=g.seq, text=g.text,
                        source_kind=g.source_kind, location=g.location.compact())
            for g in out.segments if g.evidence_id in valid_ev]
    # Embedding may call a model for many seconds: do it before anything is written, so this
    # session doesn't hold SQLite's write lock (and block other agents) meanwhile.
    search.embed_segments(rows)
    with _lock:
        counts = {"segments": 0, "findings": 0, "entities": 0, "relations": 0, "events": 0, "dropped": 0}

        def ok(sources):  # citations must point at evidence in THIS case
            return [x for x in sources if x.evidence_id in valid_ev]

        # segments
        s.add_all(rows)
        s.flush()
        search.index_segments(s, rows)
        counts["segments"] = len(rows)

        # findings
        for af in out.findings:
            srcs = ok(af.sources)
            if len(srcs) != len(af.sources):
                counts["dropped"] += 1
                continue
            conf = combine(af.base, af.factors)
            fp = fingerprint(out.agent, af.category, af.claim, srcs)
            f = Finding(case_id=case_id, job_id=job_id, label="", fingerprint=fp,  # label set by critic
                        agent=out.agent, category=af.category, claim=af.claim[:4000], rationale=af.rationale,
                        confidence=conf,
                        confidence_factors=[{"name": "base_prior", "multiplier": af.base,
                                             "reason": "prior for observation method"}]
                        + [x.model_dump() for x in af.factors])
            apply_review(f, latest_review(s, case_id, fp))
            s.add(f)
            s.flush()
            for src in srcs:
                _cite(s, case_id, "finding", f.id, src, out.agent, conf)
            counts["findings"] += 1

        # entities (mentions become citations on the resolved entity)
        for ae in out.entities:
            srcs = ok(ae.sources)
            if not srcs or not ae.name.strip():
                counts["dropped"] += 1
                continue
            conf = combine(ae.base, ae.factors)
            ent = _entity(s, case_id, job_id, ae.name, ae.type, conf)
            for src in srcs:
                _cite(s, case_id, "entity", ent.id, src, out.agent, conf)
            counts["entities"] += 1

        # relationships
        for ar in out.relations:
            srcs = ok(ar.sources)
            if not srcs or norm_name(ar.src) == norm_name(ar.dst):
                counts["dropped"] += 1
                continue
            conf = combine(ar.base, ar.factors)
            a = _entity(s, case_id, job_id, ar.src, ar.src_type, conf)
            b = _entity(s, case_id, job_id, ar.dst, ar.dst_type, conf)
            rel = Relationship(case_id=case_id, job_id=job_id, src_id=a.id, dst_id=b.id, label=ar.label[:80],
                               kind=ar.kind, agent=out.agent, confidence=conf,
                               confidence_factors=[{"name": "base_prior", "multiplier": ar.base,
                                                    "reason": "prior for observation method"}]
                               + [x.model_dump() for x in ar.factors],
                               rationale=ar.rationale, weight=len(srcs))
            s.add(rel)
            s.flush()
            for src in srcs:
                _cite(s, case_id, "relationship", rel.id, src, out.agent, conf)
            counts["relations"] += 1

        # timeline events
        for ev in out.events:
            srcs = ok(ev.sources)
            if not srcs:
                counts["dropped"] += 1
                continue
            conf = combine(ev.base, ev.factors)
            te = TimelineEvent(case_id=case_id, job_id=job_id, when_text=ev.when_text[:100], ts=ev.ts,
                               precision=ev.precision, description=ev.description[:2000], agent=out.agent,
                               origin=ev.origin, confidence=conf,
                               confidence_factors=[{"name": "base_prior", "multiplier": ev.base,
                                                    "reason": "prior for observation method"}]
                               + [x.model_dump() for x in ev.factors])
            s.add(te)
            s.flush()
            for src in srcs:
                _cite(s, case_id, "event", te.id, src, out.agent, conf)
            counts["events"] += 1
        s.flush()
        return counts


def citations_for(s: Session, owner_type: str, owner_ids: list[str]) -> dict[str, list[Citation]]:
    out: dict[str, list[Citation]] = {}
    if not owner_ids:
        return out
    for i in range(0, len(owner_ids), 500):
        for c in s.scalars(select(Citation).where(Citation.owner_type == owner_type,
                                                  Citation.owner_id.in_(owner_ids[i:i + 500]))):
            out.setdefault(c.owner_id, []).append(c)
    return out
