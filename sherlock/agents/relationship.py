"""Relationship Agent (fed by the Video/Image Agent's per-frame objects and the
Document Agent's entities + explicit relations).

* Consolidates duplicate explicit relations (same src, dst, label) and boosts
  confidence when independent sources agree.
* Builds co-occurrence edges: entities mentioned in the same paragraph/segment, or
  visible in the same image/frame. Co-occurrence is labelled as such: it shows
  that two things appear together, NOT that they are connected.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from sqlalchemy import select

from sherlock.agents.base import AgentContext
from sherlock.confidence import BASE, combine, f
from sherlock.db import session_scope
from sherlock.models import Citation, Entity, EvidenceItem, Relationship
from sherlock.provenance import independence_keys
from sherlock.schemas import AgentOutput

AGENT = "relationship"
MAX_ENTITIES_PER_CONTEXT = 12


def _context_key(c: Citation):
    loc = c.location or {}
    if loc.get("field"):
        return None  # metadata fields are not a shared "scene"
    if loc.get("frame") is not None or loc.get("timestamp_s") is not None and loc.get("bbox"):
        return (c.evidence_id, "frame", loc.get("frame"), loc.get("timestamp_s"))
    if loc.get("bbox") is not None and loc.get("segment_seq") is None:
        return (c.evidence_id, "image")
    if loc.get("segment_seq") is not None:
        return (c.evidence_id, "seg", loc.get("segment_seq"))
    if loc.get("timestamp_s") is not None:
        return (c.evidence_id, "t", int(loc["timestamp_s"] // 30))
    return None


def _compatible(short: list[str], full: list[str]) -> bool:
    """'desai' / 'v desai' / 'vikram' (first name only is NOT used: too ambiguous) vs 'vikram desai'."""
    if len(short) > len(full) or short == full or short[-1] != full[-1]:
        return False
    for a, b in zip(short[:-1], full[:-1]):
        a = a.rstrip(".")
        if not (a == b or (len(a) == 1 and b.startswith(a))):
            return False
    return True


def resolve_aliases(s, job_id: str, ents: dict, ecites: dict) -> int:
    """Merge a person entity whose name is a surname alone or with initials ('Desai', 'V. Desai')
    into the single full-name person it is compatible with. Ambiguous cases (two people share the
    surname) are left alone, so different people are never merged by guesswork. The merged name is
    kept as an alias for review."""
    persons = [e for e in ents.values() if e.type in ("person", "other")]
    full = [e for e in persons if e.type == "person" and len(e.norm_name.split()) >= 2
            and all(len(t) > 1 for t in e.norm_name.split())]
    merged = 0
    for e in sorted(persons, key=lambda x: len(x.norm_name.split())):
        toks = e.norm_name.split()
        if not toks or e.id not in ents or e in full:
            continue
        cands = [F for F in full if F.id != e.id and F.id in ents and _compatible(toks, F.norm_name.split())]
        if len(cands) != 1:
            continue
        target = cands[0]
        for c in ecites.pop(e.id, []):
            c.owner_id = target.id
            ecites[target.id].append(c)
        for r in s.scalars(select(Relationship).where(Relationship.job_id == job_id,
                                                      (Relationship.src_id == e.id) | (Relationship.dst_id == e.id))):
            r.src_id = target.id if r.src_id == e.id else r.src_id
            r.dst_id = target.id if r.dst_id == e.id else r.dst_id
        aliases = list(target.aliases or [])
        for a in [e.name, *(e.aliases or [])]:
            if a != target.name and a not in aliases:
                aliases.append(a)
        target.aliases = aliases
        target.confidence = max(target.confidence, e.confidence)
        s.delete(e)
        del ents[e.id]
        merged += 1
    s.flush()
    return merged


def run(ctx: AgentContext) -> AgentOutput:
    out = AgentOutput(agent=AGENT)
    for up in ("document", "media"):
        if ctx.upstream_status.get(up) not in ("done", "skipped", None):
            out.warnings.append(f"{up} agent did not complete; relationship graph may be incomplete")
    with session_scope() as s:
        sha = independence_keys(s, ctx.case_id, ctx.job_id)  # evidence id -> independent-source group
        ents = {e.id: e for e in s.scalars(select(Entity).where(Entity.job_id == ctx.job_id))}
        ecites = defaultdict(list)
        for c in s.scalars(select(Citation).where(Citation.case_id == ctx.case_id, Citation.owner_type == "entity")):
            if c.owner_id in ents:
                ecites[c.owner_id].append(c)

        # 0. merge short / initialled person names into the one full name they can refer to
        aliased = resolve_aliases(s, ctx.job_id, ents, ecites)

        # 1. consolidate explicit relations
        rels = s.scalars(select(Relationship).where(Relationship.job_id == ctx.job_id)).all()
        rcites = defaultdict(list)
        for c in s.scalars(select(Citation).where(Citation.case_id == ctx.case_id,
                                                  Citation.owner_type == "relationship")):
            rcites[c.owner_id].append(c)
        groups = defaultdict(list)
        for r in rels:
            groups[(r.src_id, r.dst_id, r.label.lower().strip())].append(r)
        merged = 0
        for members in groups.values():
            keep = max(members, key=lambda r: r.confidence)
            for r in members:
                if r is keep:
                    continue
                for c in rcites[r.id]:
                    c.owner_id = keep.id
                    rcites[keep.id].append(c)
                s.delete(r)
                merged += 1
            independent = len({sha.get(c.evidence_id) for c in rcites[keep.id]})
            keep.weight = len(rcites[keep.id])
            if independent > 1:
                factors = list(keep.confidence_factors) + [
                    f("corroborated", min(1.3, 1 + 0.1 * (independent - 1)),
                      f"stated in {independent} independent sources").model_dump()]
                keep.confidence_factors = factors
                keep.confidence = combine(1.0, [f(x["name"], x["multiplier"], x["reason"]) for x in factors])

        # 2. co-occurrence edges
        contexts = defaultdict(dict)  # key -> {entity_id: citation}
        for eid, cs in ecites.items():
            for c in cs:
                k = _context_key(c)
                if k:
                    contexts[k].setdefault(eid, c)
        pairs = defaultdict(list)  # (a,b) -> [(key, cit_a, cit_b)]
        for k, members in contexts.items():
            if len(members) > MAX_ENTITIES_PER_CONTEXT:
                continue
            for a, b in combinations(sorted(members), 2):
                if ents[a].norm_name == ents[b].norm_name:
                    continue
                pairs[(a, b)].append((k, members[a], members[b]))
        explicit_pairs = {(r.src_id, r.dst_id) for r in rels} | {(r.dst_id, r.src_id) for r in rels}
        n_co = 0
        for (a, b), occ in pairs.items():
            visual = any(k[1] in ("frame", "image") for k, _, _ in occ)
            independent = len({sha.get(k[0]) for k, _, _ in occ})
            factors = [f("base_prior", BASE["co_occurrence"], "co-occurrence is weak evidence of a connection")]
            if len(occ) > 1:
                factors.append(f("repeated", min(1.5, 1 + 0.1 * (len(occ) - 1)), f"appear together in {len(occ)} contexts"))
            if independent > 1:
                factors.append(f("independent_sources", min(1.3, 1 + 0.1 * (independent - 1)),
                                 f"across {independent} independent files"))
            conf = combine(1.0, factors)
            label = "appear_together" if visual else "co_mentioned"
            rel = Relationship(case_id=ctx.case_id, job_id=ctx.job_id, src_id=a, dst_id=b, label=label,
                               kind="co-occurrence", agent=AGENT, confidence=conf,
                               confidence_factors=[x.model_dump() for x in factors], weight=len(occ),
                               rationale=("visible in the same image/frame" if visual else "mentioned in the same passage")
                               + ("; an explicit relation is also recorded" if (a, b) in explicit_pairs else ""))
            s.add(rel)
            s.flush()
            for k, ca, cb in occ[:20]:
                for c in (ca, cb):
                    s.add(Citation(case_id=ctx.case_id, owner_type="relationship", owner_id=rel.id,
                                   evidence_id=c.evidence_id, location=c.location, quote=c.quote,
                                   agent=AGENT, confidence=conf))
            n_co += 1
    out.metrics.update(entities=len(ents), aliases_merged=aliased, explicit_relations=len(rels) - merged,
                       merged_duplicates=merged,
                       co_occurrence_edges=n_co)
    return out
