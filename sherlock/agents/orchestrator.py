"""Investigation Orchestrator.

Graph (LangGraph, parallel branches run concurrently):

            +--> evidence --> forensic ------+
    plan ---+--> document --> timeline ------+--> critic --> report
            +--> media ----+                 |
                           +-> relationship -+
              document ----+

* Each agent runs through `_run_agent`: AgentRun row, retries with backoff, failure
  isolation (a failed agent is recorded and downstream agents still run on partial
  data, with a warning), persistence of outputs to the shared store, progress
  updates and an audit entry.
* A run first clears the case's previous derived data (reviews are kept and
  re-applied by fingerprint; earlier reports remain as history).
"""
from __future__ import annotations

import logging
import operator
import time
import traceback
from datetime import datetime, timezone
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from sherlock import audit, capabilities, storage, store
from sherlock.agents import critic, document, evidence, forensic, media, relationship, timeline
from sherlock.agents.base import AgentContext
from sherlock.config import get_settings
from sherlock.db import session_scope
from sherlock.llm import get_llm
from sherlock.models import AgentRun, Case, EvidenceItem, Job
from sherlock.schemas import AgentOutput

log = logging.getLogger("sherlock.orchestrator")

WEIGHTS = {"plan": 5, "evidence": 15, "document": 20, "media": 20, "forensic": 8, "timeline": 8,
           "relationship": 8, "critic": 8, "report": 8}
NEEDS = {"document": ("document", "email"), "media": ("image", "video", "audio")}


def _merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class OrchState(TypedDict, total=False):
    case_id: str
    job_id: str
    statuses: Annotated[dict, _merge]
    log: Annotated[list, operator.add]


def _now():
    return datetime.now(timezone.utc)


AGENT_ORDER = ["plan", "evidence", "document", "media", "forensic", "timeline", "relationship", "critic", "report"]


def overall_progress(runs) -> float:
    """Weighted job progress; a running agent counts in proportion to its own units done."""
    got = 0.0
    for r in runs:
        w = WEIGHTS.get(r.agent, 0)
        if r.status != "running":
            got += w
        elif r.total_units:
            got += w * min(1.0, r.done_units / r.total_units)
    return round(got / sum(WEIGHTS.values()), 3)


def _progress(job_id: str, agent: str, stage: str) -> None:
    """Recompute progress and stage from the AgentRun rows. Agents in parallel branches call
    this concurrently; deriving both values from the database (not from the caller) means the
    last writer still stores the true state instead of only its own agent's stage."""
    with session_scope() as s:
        job = s.get(Job, job_id)
        runs = s.scalars(select(AgentRun).where(AgentRun.job_id == job_id)).all()
        running = sorted({r.agent for r in runs if r.status == "running"})
        job.progress = overall_progress(runs)
        job.stage = (", ".join(running) + " running") if running else stage


def _run_agent(name: str, fn: Callable[[AgentContext], object], state: OrchState, ctx_extra: dict) -> str:
    case_id, job_id = state["case_id"], state["job_id"]
    with session_scope() as s:
        run = AgentRun(job_id=job_id, agent=name, status="running")
        s.add(run)
        s.flush()
        run_id = run.id
        kinds = NEEDS.get(name)
        has_work = True
        if kinds:
            has_work = bool(s.scalars(select(EvidenceItem.id).where(
                EvidenceItem.case_id == case_id, EvidenceItem.kind.in_(kinds),
                EvidenceItem.scan_status != "infected")).first())
        if not has_work:
            run.status, run.finished_at = "skipped", _now()
            run.summary = {"reason": "no evidence of a matching type"}
    if not has_work:
        _progress(job_id, name, f"{name} skipped")
        return "skipped"
    _progress(job_id, name, f"{name} running")
    retries = get_settings().agent_retries
    err = ""
    for attempt in range(1, retries + 2):
        ctx = AgentContext(case_id=case_id, job_id=job_id, upstream_status=dict(state.get("statuses") or {}),
                           run_id=run_id, **ctx_extra)
        ctx.bind_thread()
        try:
            out = fn(ctx)
            summary: dict
            with session_scope() as s:
                if isinstance(out, AgentOutput):
                    counts = store.persist(s, case_id, job_id, out)
                    summary = {"counts": counts, "warnings": out.warnings[:100], "metrics": out.metrics}
                else:
                    summary = {"result": out}
                run = s.get(AgentRun, run_id)
                run.status, run.attempts, run.finished_at, run.summary = "done", attempt, _now(), summary
            audit.record("agent.completed", actor=f"agent:{name}", case_id=case_id, target_type="job",
                         target_id=job_id, details={"attempt": attempt, **{k: v for k, v in summary.items()
                                                                          if k != "warnings"}})
            _progress(job_id, name, f"{name} done")
            return "done"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            log.warning("agent %s attempt %d failed: %s", name, attempt, err)
            log.debug(traceback.format_exc())
            if attempt <= retries:
                time.sleep(min(2 ** attempt, 20))
    with session_scope() as s:
        run = s.get(AgentRun, run_id)
        run.status, run.attempts, run.finished_at, run.error = "failed", retries + 1, _now(), err[:2000]
    audit.record("agent.failed", actor=f"agent:{name}", case_id=case_id, target_type="job", target_id=job_id,
                 details={"error": err[:500]})
    _progress(job_id, name, f"{name} failed")
    return "failed"


def build_graph(ctx_extra: dict):
    def node(name, fn):
        def _n(state: OrchState):
            return {"statuses": {name: _run_agent(name, fn, state, ctx_extra)}}
        return _n

    def plan(state: OrchState):
        with session_scope() as s:
            s.add(AgentRun(job_id=state["job_id"], agent="plan", status="done", attempts=1, finished_at=_now(),
                           summary={"capabilities": ctx_extra["capabilities"]}))
        _progress(state["job_id"], "plan", "planned")
        return {"statuses": {"plan": "done"}}

    def report_node(state: OrchState):
        from sherlock.report import build_report

        def _r(ctx: AgentContext):
            with session_scope() as s:
                rep = build_report(s, ctx.case_id, ctx.job_id)
                return {"report_id": rep.id, "version": rep.version}
        return {"statuses": {"report": _run_agent("report", _r, state, ctx_extra)}}

    g = StateGraph(OrchState)
    g.add_node("plan", plan)
    for name, mod in (("evidence", evidence), ("document", document), ("media", media),
                      ("forensic", forensic), ("timeline", timeline), ("relationship", relationship),
                      ("critic", critic)):
        g.add_node(name, node(name, mod.run))
    g.add_node("report", report_node)
    g.add_edge(START, "plan")
    for n in ("evidence", "document", "media"):
        g.add_edge("plan", n)
    g.add_edge("evidence", "forensic")                 # Forensic fed by Evidence
    g.add_edge("document", "timeline")                 # Timeline fed by Document
    g.add_edge(["media", "document"], "relationship")  # Relationship fed by Media (+ Document entities)
    g.add_edge(["forensic", "timeline", "relationship"], "critic")
    g.add_edge("critic", "report")
    g.add_edge("report", END)
    return g.compile()


def run_job(job_id: str) -> str:
    """Execute an analysis job end to end. Returns final job status."""
    from sherlock import jobs

    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None:  # e.g. its case was deleted (cascade) after the job was queued
            log.error("job %s not found; nothing to run", job_id)
            return "failed"
        case_id = job.case_id
    try:
        with session_scope() as s:
            job = s.get(Job, job_id)
            case = s.get(Case, case_id)
            if case is None:
                raise LookupError(f"case {case_id} no longer exists")
            question = case.question
            job.status, job.started_at, job.stage, job.progress, job.error = "running", _now(), "starting", 0.0, ""
            job.worker_id, job.heartbeat_at, job.attempts = jobs.WORKER_ID, _now(), (job.attempts or 0) + 1
            caps = capabilities.detect()
            job.capabilities = caps
            store.clear_case(s, case_id)
            for (eid,) in s.execute(select(EvidenceItem.id).where(EvidenceItem.case_id == case_id)):
                storage.clear_derived(eid)
        audit.record("job.started", actor="orchestrator", case_id=case_id, target_type="job", target_id=job_id,
                     details={"capabilities": caps})
        with jobs.heartbeat(job_id):
            llm = get_llm()
            workers = get_settings().analysis_workers or (1 if getattr(llm, "name", "") == "ollama" else 3)
            graph = build_graph({"llm": llm, "capabilities": caps, "question": question, "workers": workers})
            final = graph.invoke({"case_id": case_id, "job_id": job_id, "statuses": {}, "log": []})
        statuses = final.get("statuses", {})
        status = "done" if statuses.get("report") == "done" else "failed"
        failed = [k for k, v in statuses.items() if v == "failed"]
        with session_scope() as s:
            job = s.get(Job, job_id)
            job.status, job.finished_at, job.progress = status, _now(), 1.0
            job.stage = "complete" + (f" (failed agents: {', '.join(failed)})" if failed else "")
            if status == "failed":
                job.error = f"failed agents: {failed}"
    except Exception as e:
        status = "failed"
        with session_scope() as s:
            job = s.get(Job, job_id)
            if job is not None:
                job.status, job.finished_at, job.error = "failed", _now(), f"{type(e).__name__}: {e}"[:2000]
        log.exception("job %s failed", job_id)
    audit.record("job.finished", actor="orchestrator", case_id=case_id, target_type="job", target_id=job_id,
                 details={"status": status})
    return status
