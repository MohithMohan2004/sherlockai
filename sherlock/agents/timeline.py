"""Timeline Agent (fed by the Document Agent's dated events; also uses metadata
timestamps from the Evidence Agent and on-screen clocks from the Media Agent).

* Orders events chronologically (normalised ISO timestamps; undated kept separately).
* Groups events that describe the same thing on the same day across INDEPENDENT
  sources (byte-identical copies do not count) -> corroboration raises confidence.
* Flags conflicts: the same described event placed on different dates/times by
  different sources. Conflicts become findings citing both sides.
* Optional LLM pass proposes further contradictions; ids are validated.
"""
from __future__ import annotations

import re
from itertools import combinations

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from sherlock.agents.base import AgentContext
from sherlock.confidence import combine, f
from sherlock.dates import find_dates
from sherlock.db import session_scope
from sherlock.llm import LLMRefusal, wrap_untrusted
from sherlock.models import Citation, EvidenceItem, Finding, TimelineEvent, new_id
from sherlock.provenance import independence_keys
from sherlock.schemas import AgentFinding, AgentOutput, Location, SourceRef

AGENT = "timeline"
STOP = {"the", "a", "an", "at", "on", "in", "of", "to", "and", "was", "were", "is", "by", "for", "with",
        "that", "this", "i", "he", "she", "they", "we", "it", "his", "her", "their", "from", "about",
        "said", "saw", "see", "time", "date", "am", "pm"}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _tokens(desc: str) -> set[str]:
    for d in find_dates(desc):
        desc = desc.replace(d.text, " ")
    return {_stem(w) for w in re.findall(r"[a-z]+", desc.lower()) if w not in STOP and len(w) > 2}


def _sim(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class XConflict(BaseModel):
    event_a: str      # item id, e.g. "E3" or "S7"
    event_b: str
    explanation: str


class XConflicts(BaseModel):
    # Reasoning comes first so a model writing JSON top to bottom works out the links
    # (speaker -> person -> vehicle -> location record) before it commits to a list.
    # Required in the schema the model is given; tolerated if a model in plain JSON mode omits it.
    model_config = ConfigDict(json_schema_extra={"required": ["analysis", "conflicts"]})
    analysis: str = ""
    conflicts: list[XConflict]


def run(ctx: AgentContext) -> AgentOutput:
    out = AgentOutput(agent=AGENT)
    if ctx.upstream_status.get("document") not in ("done", "skipped", None):
        out.warnings.append("Document Agent did not complete; timeline may be incomplete")
    with session_scope() as s:
        events = s.scalars(select(TimelineEvent).where(TimelineEvent.job_id == ctx.job_id)).all()
        _reset(events)
        cites = {}
        for c in s.scalars(select(Citation).where(Citation.case_id == ctx.case_id, Citation.owner_type == "event")):
            cites.setdefault(c.owner_id, []).append(c)
        sha = dict(s.execute(select(EvidenceItem.id, EvidenceItem.sha256)
                             .where(EvidenceItem.case_id == ctx.case_id)).all())
        content = [e for e in events if e.origin == "content" and e.id in cites]
        # Compare model descriptions AND the verbatim source quotes, so paraphrasing by an LLM
        # cannot hide a conflict.
        toks = {e.id: _tokens(e.description + " " + " ".join(c.quote for c in cites[e.id][:2])) for e in content}
        src_hash = {e.id: {sha.get(c.evidence_id) for c in cites[e.id]} for e in content}
        # Independence: near-identical revisions and email attachments count as one source.
        prov = independence_keys(s, ctx.case_id, ctx.job_id)
        src_key = {e.id: {prov.get(c.evidence_id, c.evidence_id) for c in cites[e.id]} for e in content}

        # --- corroboration groups (union-find over similar same-day events from independent sources)
        parent = {e.id: e.id for e in content}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        conflicts = 0
        for a, b in combinations(content, 2):
            if not a.ts or not b.ts or _sim(toks[a.id], toks[b.id]) < 0.5:
                continue
            same_src = bool(src_hash[a.id] & src_hash[b.id])
            same_day = a.ts[:10] == b.ts[:10]
            time_clash = (same_day and a.precision in ("minute", "second") and b.precision in ("minute", "second")
                          and abs(_minutes(a.ts) - _minutes(b.ts)) > 30)
            if same_day and not time_clash:
                # same event: group it (identical copies are grouped too, but only
                # independent files count as corroboration below)
                parent[find(a.id)] = find(b.id)
            elif not same_src:
                conflicts += 1
                revision = bool(src_key[a.id] & src_key[b.id])
                fid = new_id()[:8]
                for e in (a, b):
                    e.flags = list(e.flags or []) + [f"conflict:{fid}"]
                srcs = [SourceRef(evidence_id=c.evidence_id, location=Location(**c.location), quote=c.quote)
                        for c in cites[a.id][:1] + cites[b.id][:1]]
                lead = ("Two near-identical versions of the same document disagree on timing"
                        if revision else "Sources disagree on timing")
                out.findings.append(AgentFinding(
                    category="timeline_conflict",
                    claim=(f"{lead}: \"{a.description[:140]}\" gives {a.when_text} "
                           f"while \"{b.description[:140]}\" gives {b.when_text}."),
                    sources=srcs, base=0.7,
                    factors=[f("textual_similarity", 0.8 + 0.2 * _sim(toks[a.id], toks[b.id]),
                               "events matched by wording similarity; they may describe different occurrences")],
                    rationale=f"conflict group {fid}: same described event, different "
                              f"{'times' if time_clash else 'dates'}, "
                              + ("files share most of their wording, so one was probably revised from the "
                                 "other; the changed detail is worth examining" if revision
                                 else "independent sources")))

        groups: dict[str, list[TimelineEvent]] = {}
        for e in content:
            groups.setdefault(find(e.id), []).append(e)
        corroborated = 0
        for members in groups.values():
            gid = new_id()
            independent = len({h for m in members for h in src_key[m.id]})
            for m in members:
                m.group_id = gid
                if independent > 1:
                    fac = f("corroborated", min(1.3, 1 + 0.1 * (independent - 1)),
                            f"same event reported by {independent} independent sources")
                    factors = list(m.confidence_factors or []) + [fac.model_dump()]
                    m.confidence_factors = factors
                    m.confidence = combine(1.0, [f(x["name"], x["multiplier"], x["reason"]) for x in factors])
                    corroborated += 1
        for e in events:
            if e.origin == "metadata" and not e.group_id:
                e.group_id = new_id()

        s.commit()  # release the write lock before any slow network call (other agents run in parallel)

        # --- optional LLM contradiction pass over dated events AND statements.
        # Statements matter: "I did not go to the godown" has no date but can contradict a GPS log.
        if ctx.llm is not None:
            try:
                conflicts += _llm_conflicts(ctx, s, content, cites, out)
            except LLMRefusal as e:
                out.warnings.append(f"LLM contradiction check declined: {e}")
            except Exception as e:
                out.warnings.append(f"LLM contradiction check failed: {type(e).__name__}: {str(e)[:300]}")
    out.metrics.update(events=len(events), dated=sum(1 for e in events if e.ts), conflicts=conflicts,
                       corroborated_events=corroborated)
    return out


def _reset(events: list[TimelineEvent]) -> None:
    """Undo what an earlier attempt of this agent wrote, so a retry gives the same result
    (the first attempt commits before the LLM pass, so its changes survive a failure)."""
    for e in events:
        e.group_id = ""
        e.flags = [x for x in (e.flags or []) if not str(x).startswith("conflict:")]
        factors = list(e.confidence_factors or [])
        kept = [x for x in factors if x.get("name") != "corroborated"]
        if len(kept) != len(factors):
            e.confidence_factors = kept
            e.confidence = combine(1.0, [f(x["name"], x["multiplier"], x["reason"]) for x in kept])


CONFLICT_SYSTEM = (
    "You check items extracted from case evidence ([E#] dated events, [S#] statements; the source file "
    "is given in parentheses) for direct factual contradictions between two items: the same occurrence "
    "described with incompatible time, place, participants or actions.\n"
    "Work in `analysis` first (at most 150 words):\n"
    "1. Find denials and alibis: statements that someone did NOT go somewhere, was elsewhere, went home, "
    "or did not do something. 'The speaker' or 'I' means the author of that statement's source file; "
    "identify who that is from the other items of the same file.\n"
    "2. For each, look for items about the same person OR something tied to them (their vehicle, phone, "
    "registration number) that place them or it at that place or time: GPS or call records, CCTV, "
    "other witnesses.\n"
    "3. Also compare times and places that different sources give for the same occurrence.\n"
    "Then list each clear contradiction in `conflicts`, referencing the two bracketed ids exactly "
    "(e.g. S7 and E3) with a one-sentence explanation. A record about someone's vehicle being somewhere "
    "contradicts their statement that they did not go there. Do not speculate about who is lying or why.")


def _conflict_batches(lines: list[str], budget: int) -> list[list[int]]:
    """Index batches for the contradiction check. Everything fits -> one batch. Otherwise split into
    blocks of at most budget/2 characters and pair every two blocks, so every pair of items is
    compared at least once; nothing is dropped."""
    if sum(len(ln) + 1 for ln in lines) <= budget:
        return [list(range(len(lines)))]
    half, blocks, cur, used = max(budget // 2, 1), [], [], 0
    for i, ln in enumerate(lines):
        if cur and used + len(ln) + 1 > half:
            blocks.append(cur)
            cur, used = [], 0
        cur.append(i)
        used += len(ln) + 1
    if cur:
        blocks.append(cur)
    if len(blocks) == 1:
        return blocks
    return [a + b for a, b in combinations(blocks, 2)]


def _llm_conflicts(ctx: AgentContext, s, content: list[TimelineEvent], cites: dict, out: AgentOutput) -> int:
    """LLM contradiction pass over dated events AND statements. Returns the number of conflicts added."""
    conflicts = 0
    stmts = s.scalars(select(Finding).where(Finding.job_id == ctx.job_id, Finding.category == "statement")).all()
    fcites = {}
    for c in s.scalars(select(Citation).where(Citation.case_id == ctx.case_id, Citation.owner_type == "finding")):
        fcites.setdefault(c.owner_id, []).append(c)
    names = dict(s.execute(select(EvidenceItem.id, EvidenceItem.original_filename)
                           .where(EvidenceItem.case_id == ctx.case_id)).all())

    def origin(cl: list) -> str:
        files = sorted({names.get(c.evidence_id, "") for c in cl} - {""})
        return f" ({', '.join(files)[:80]})" if files else ""

    items: dict[str, tuple[str, object]] = {}     # short id -> ("event"|"stmt", object)
    keys, lines = [], []
    for i, e in enumerate(sorted(content, key=lambda e: e.ts or ""), start=1):
        items[f"E{i}"] = ("event", e)
        keys.append(f"E{i}")
        lines.append(f"[E{i}]{origin(cites.get(e.id, []))} {e.ts or e.when_text} :: {e.description[:200]}")
    for i, x in enumerate(stmts, start=1):
        if fcites.get(x.id):
            items[f"S{i}"] = ("stmt", x)
            keys.append(f"S{i}")
            lines.append(f"[S{i}]{origin(fcites[x.id])} {x.claim[:200]}")
    if len(lines) < 2:
        return 0
    # The answer is short, so this check can take more input per request than extraction does;
    # if it still does not fit, the items are checked in overlapping batches (never truncated).
    budget = max(3 * getattr(ctx.llm, "max_chunk_chars", 12000), 4000)
    batches = _conflict_batches(lines, budget)
    if len(batches) > 1:
        out.warnings.append(f"contradiction check ran in {len(batches)} batches covering all {len(lines)} items")
    seen, failed = set(), 0
    for batch in batches:
        try:
            res: XConflicts = ctx.llm.parse(
                CONFLICT_SYSTEM,
                [ctx.llm.text_block(wrap_untrusted("case items", "\n".join(lines[i] for i in batch)))],
                XConflicts, max_tokens=1500)
        except LLMRefusal:
            raise
        except Exception as e:
            if len(batches) == 1:
                raise
            failed += 1
            out.warnings.append(f"contradiction check batch failed: {type(e).__name__}: {str(e)[:200]}")
            continue
        allowed = {keys[i] for i in batch}
        for c in res.conflicts:
            ka, kb = c.event_a.strip("[] "), c.event_b.strip("[] ")
            if ka not in allowed or kb not in allowed or ka == kb or frozenset((ka, kb)) in seen:
                continue
            seen.add(frozenset((ka, kb)))
            (ta, a), (tb, b) = items[ka], items[kb]
            srcs = []
            for kind, obj in ((ta, a), (tb, b)):
                cl = (cites if kind == "event" else fcites).get(obj.id, [])[:1]
                srcs += [SourceRef(evidence_id=x.evidence_id, location=Location(**x.location),
                                   quote=x.quote) for x in cl]
            if len(srcs) < 2:
                continue
            fid = new_id()[:8]
            for kind, obj in ((ta, a), (tb, b)):
                if kind == "event":
                    obj.flags = list(obj.flags or []) + [f"conflict:{fid}"]
            both_events = ta == tb == "event"
            out.findings.append(AgentFinding(
                category="timeline_conflict" if both_events else "contradiction",
                claim=f"Possible contradiction: {c.explanation[:400]}",
                sources=srcs, base=0.6,
                factors=[f("model_judgement", 0.9, "contradiction proposed by LLM; check both sources")],
                rationale=f"LLM consistency check between {ka} and {kb}, group {fid}"))
            conflicts += 1
    if failed and failed == len(batches):
        raise RuntimeError("all contradiction check batches failed")
    return conflicts


def _minutes(ts: str) -> int:
    m = re.match(r"\d{4}-\d{2}-\d{2}T(\d{2}):(\d{2})", ts)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else 0
