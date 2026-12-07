"""End-to-end agent pipeline tests on the generated multi-format sample case."""
import os
import stat

import pytest
from sqlalchemy import select

from sherlock import services, storage
from sherlock.agents.orchestrator import run_job
from sherlock.db import session_scope
from sherlock.models import (AgentRun, Case, Citation, EvidenceItem, Finding, Job, Relationship, Report, TextSegment,
                             TimelineEvent, User)
from sherlock.security import hash_password


def run_case(folder):
    with session_scope() as s:
        u = User(email="t@x.io", name="T", role="investigator", password_hash=hash_password("x" * 12))
        s.add(u)
        s.flush()
        case = services.create_case(s, u, "test", question="What happened at the north gate?")
        for p in sorted(folder.iterdir()):
            with open(p, "rb") as fh:
                services.ingest(s, case, u, fh, p.name)
        job = services.enqueue_analysis(s, case, u)
        cid, jid = case.id, job.id
    status = run_job(jid)
    return cid, jid, status


def findings(jid):
    with session_scope() as s:
        return s.scalars(select(Finding).where(Finding.job_id == jid)).all()


def test_rule_based_pipeline_end_to_end(sample_case):
    cid, jid, status = run_case(sample_case)
    assert status == "done"
    with session_scope() as s:
        runs = {r.agent: r.status for r in s.scalars(select(AgentRun).where(AgentRun.job_id == jid))}
        assert runs == {"plan": "done", "evidence": "done", "document": "done", "media": "done", "forensic": "done",
                        "timeline": "done", "relationship": "done", "critic": "done", "report": "done"}
        fs = s.scalars(select(Finding).where(Finding.job_id == jid)).all()
        cats = {f.category for f in fs}
        # every finding has provenance: evidence id, agent, confidence, created_at
        for f in fs:
            cs = s.scalars(select(Citation).where(Citation.owner_type == "finding", Citation.owner_id == f.id)).all()
            assert cs, f"finding without citation: {f.claim}"
            assert all(c.agent and c.created_at and 0 < c.confidence <= 1 for c in cs)
            assert f.status in ("supported", "unverified") and f.label.startswith("F-")
        labels = [f.label for f in fs]
        assert len(labels) == len(set(labels))
        # planted conditions
        assert any(f.category == "timeline_conflict" and "Rahul Verma" in f.claim for f in fs), "timeline conflict missed"
        assert any(f.category == "security" for f in fs), "prompt-injection text not flagged"
        assert any(f.category == "security" and '("Note to automated systems' in f.claim for f in fs), \
            "injection quote must start at the sentence start"
        assert not any(f.category == "statement" and "ignore previous instructions" in f.claim.lower() for f in fs)
        assert any("near-identical images" in f.claim for f in fs)
        assert any("Photoshop" in f.claim for f in fs)
        assert any("DOCX modified time" in f.claim for f in fs)
        assert any("re-)encoded" in f.claim for f in fs)
        assert {"statement", "integrity", "authenticity", "duplicate"} <= cats
        # forensic flags fed into the critic
        hedged = next(f for f in fs if "I saw Rahul Verma" in f.claim)
        names = {x["name"] for x in hedged.confidence_factors}
        assert {"hedged_language", "source_flagged"} <= names and hedged.status == "unverified"
        # timeline, graph, search index populated with locations
        evs = s.scalars(select(TimelineEvent).where(TimelineEvent.job_id == jid)).all()
        assert any(e.origin == "metadata" for e in evs) and any(e.flags for e in evs)
        rels = s.scalars(select(Relationship).where(Relationship.job_id == jid)).all()
        assert rels and all(r.kind in ("explicit", "co-occurrence") for r in rels)
        pdf_seg = s.scalars(select(TextSegment).where(TextSegment.job_id == jid, TextSegment.location["page"].as_integer() == 1)).first()
        assert pdf_seg is not None
        rep = s.scalars(select(Report).where(Report.job_id == jid)).one()
        c = rep.content
        for d in c["key_findings"] + c["forensic"] + c["timeline_conflicts"]:
            assert d["citations"] and all(x["link"].startswith("http://test/#/case/") for x in d["citations"])
        assert c["summary"]["method"] == "template"
        assert any("No LLM configured" in x for x in c["limitations"])
        # originals untouched and read-only
        for ev in s.scalars(select(EvidenceItem).where(EvidenceItem.case_id == cid)):
            p = storage.path_for_key(ev.storage_key)
            assert storage.sha256_file(p) == ev.sha256
            assert not os.stat(p).st_mode & stat.S_IWUSR


def test_rerun_is_idempotent_and_keeps_reviews(sample_case):
    cid, jid, _ = run_case(sample_case)
    n1 = len(findings(jid))
    with session_scope() as s:
        f = s.scalars(select(Finding).where(Finding.job_id == jid, Finding.category == "statement")).first()
        u = s.scalars(select(User)).first()
        from sherlock.models import Review
        from sherlock.store import apply_review
        r = Review(case_id=cid, fingerprint=f.fingerprint, finding_id=f.id, user_id=u.id, action="reject", note="n/a")
        s.add(r)
        fp = f.fingerprint
        job2 = services.enqueue_analysis(s, s.get(Case, cid), u)
        jid2 = job2.id
    assert run_job(jid2) == "done"
    fs2 = findings(jid2)
    assert len(fs2) == n1, "re-run must replace, not duplicate"
    assert next(x for x in fs2 if x.fingerprint == fp).review_status == "rejected"
    with session_scope() as s:
        assert not s.scalars(select(Finding).where(Finding.job_id == jid)).all(), "old derived data cleared"


def test_llm_path_drops_hallucinations(sample_case, fake_llm):
    cid, jid, status = run_case(sample_case)
    assert status == "done"
    fs = findings(jid)
    fake = [f for f in fs if f.claim == "The suspect confessed."]
    assert fake and all(f.status == "unverified" for f in fake), "ungrounded claim must be unverified"
    assert all(any(x["name"] == "quote_not_found" for x in f.confidence_factors) for f in fake)
    with session_scope() as s:
        assert not s.scalars(select(Relationship).where(Relationship.label == "conspired_with")).all(), \
            "ungrounded relation must be dropped"
        rep = s.scalars(select(Report).where(Report.job_id == jid)).one().content
    assert all(f["claim"] != "The suspect confessed." for f in rep["key_findings"])
    assert any(f["claim"] == "The suspect confessed." for f in rep["unverified"])
    # summary: only sentences citing real findings survive
    assert rep["summary"]["method"] == "llm"
    assert [x["text"] for x in rep["summary"]["sentences"]] == ["A documented observation."]
    assert rep["summary"]["dropped_uncited_sentences"] == 2
    # vision output: bounding boxes + frame timestamps, people not identified
    visual = [f for f in fs if f.category == "visual"]
    assert any("Not identified" in f.claim for f in visual)
    with session_scope() as s:
        locs = [c.location for c in s.scalars(select(Citation).where(Citation.agent == "media"))]
    assert any("bbox" in l for l in locs) and any("timestamp_s" in l for l in locs)
    # every LLM call wrapped evidence as untrusted data
    assert fake_llm.calls and all("untrusted_evidence" in c["text"] for c in fake_llm.calls)


def test_agent_failure_is_isolated(sample_case, monkeypatch):
    from sherlock.agents import media

    def boom(ctx):
        raise RuntimeError("simulated crash")
    monkeypatch.setattr(media, "run", boom)
    # rebuild graph uses media.run at build time
    cid, jid, status = run_case(sample_case)
    with session_scope() as s:
        runs = {r.agent: r for r in s.scalars(select(AgentRun).where(AgentRun.job_id == jid))}
        assert runs["media"].status == "failed" and "simulated crash" in runs["media"].error
        assert runs["relationship"].status == "done" and runs["report"].status == "done"
        rep = s.scalars(select(Report).where(Report.job_id == jid)).one().content
    assert any("media agent failed" in x for x in rep["limitations"])


def test_dates_found_even_if_llm_skips_events(sample_case, fake_llm, monkeypatch):
    """A weak model that extracts no events must not hide the planted timeline conflict."""
    orig = fake_llm._parse

    def no_events(system, content, schema, max_tokens):
        res = orig(system, content, schema, max_tokens)
        if schema.__name__ == "XOut":
            res.events = []
        return res
    monkeypatch.setattr(fake_llm, "_parse", no_events)
    cid, jid, status = run_case(sample_case)
    assert status == "done"
    assert any(f.category == "timeline_conflict" and "Rahul Verma" in f.claim for f in findings(jid))


def test_llm_flags_statement_vs_event_contradiction(sample_case, fake_llm, monkeypatch):
    """The contradiction check covers undated statements too, and only accepts real item ids."""
    orig = fake_llm._parse

    def conflicts(system, content, schema, max_tokens):
        if schema.__name__ == "XConflicts":
            text = " ".join(b.get("text", "") for b in content)
            assert "[E1]" in text and "[S1]" in text
            return schema.model_validate({"conflicts": [
                {"event_a": "S1", "event_b": "E1", "explanation": "statement and event disagree"},
                {"event_a": "S1", "event_b": "X99", "explanation": "invented id must be ignored"}]})
        return orig(system, content, schema, max_tokens)
    monkeypatch.setattr(fake_llm, "_parse", conflicts)
    cid, jid, status = run_case(sample_case)
    fs = [f for f in findings(jid) if f.category == "contradiction"]
    assert len(fs) == 1 and "statement and event disagree" in fs[0].claim
    with session_scope() as s:
        cs = s.scalars(select(Citation).where(Citation.owner_type == "finding", Citation.owner_id == fs[0].id)).all()
        assert len(cs) == 2
        rep = s.scalars(select(Report).where(Report.job_id == jid)).one().content
    assert any(d["category"] == "contradiction" for d in rep["timeline_conflicts"] + rep["unverified"])


def test_truncated_chunks_are_split_not_abandoned(sample_case, fake_llm, monkeypatch):
    """When a chunk's answer is cut off, the chunk is halved and retried; the document stays on the LLM path."""
    from sherlock import llm as llm_mod
    orig = fake_llm._parse
    fake_llm.max_chunk_chars = 100000   # force multi-segment chunks so splitting is possible

    def picky(system, content, schema, max_tokens):
        text = " ".join(b.get("text", "") for b in content)
        if schema.__name__ == "XOut" and text.count("\n\n") > 3:
            raise llm_mod.TruncatedOutput("too long")
        return orig(system, content, schema, max_tokens)
    monkeypatch.setattr(fake_llm, "_parse", picky)
    cid, jid, status = run_case(sample_case)
    with session_scope() as s:
        doc = s.scalars(select(AgentRun).where(AgentRun.job_id == jid, AgentRun.agent == "document")).one()
    assert set(doc.summary["metrics"]["engines"].values()) == {"llm"}
    assert any(f.claim == "The suspect confessed." for f in findings(jid))  # LLM output did arrive
