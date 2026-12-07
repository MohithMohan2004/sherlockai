"""Document Agent: PDF (incl. OCR of scanned pages), DOCX, TXT/MD/CSV/LOG, HTML and
email (.eml). Extracts text segments with locations, then entities, claims, dated
events and explicit relations. Feeds the Timeline Agent (events) and the
Relationship Agent (entities/relations)."""
from __future__ import annotations

from sherlock.agents.base import AgentContext, EvidenceRef, merge
from sherlock.agents.textanalysis import analyse_text
from sherlock.extractors import extract_segments
from sherlock.schemas import AgentOutput

AGENT = "document"


def run(ctx: AgentContext) -> AgentOutput:
    out = AgentOutput(agent=AGENT)
    items = ctx.evidence(kinds=("document", "email"))

    def one(ev: EvidenceRef) -> AgentOutput:
        part = AgentOutput(agent=AGENT)
        try:
            ctx.note(f"{ev.label} {ev.filename}: extracting text")
            segs, warns, info = extract_segments(ev.id, ev.mime, ev.path, ctx.llm)
            part.warnings += [f"{ev.label}: {w}" for w in warns]
            if not segs:
                part.warnings.append(f"{ev.label}: no extractable text")
                return part
            part.segments += segs
            ctx.note(f"{ev.label} {ev.filename}: finding people, events and claims")
            engine = analyse_text(ev, segs, part, ctx.llm, AGENT, ctx.question)
            if info.get("ocr_pages"):
                engine += f"+ocr({info.get('ocr_engine')})"
            part.metrics["engines"] = {ev.label: engine}
        except Exception as e:
            part.warnings.append(f"{ev.label}: {type(e).__name__}: {e}")
        return part

    ctx.set_total(len(items), f"{len(items)} document(s) to read")
    parts = ctx.map(items, one, lambda ev: f"{ev.label} {ev.filename}")
    engines = {}
    for p in parts:
        engines.update(p.metrics.pop("engines", {}))
    merge(out, parts)
    out.metrics.update(items=len(items), engines=engines)
    return out
