"""Workflow robustness: agent retries, job liveness/recovery, schema upgrade, progress."""
import io
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import inspect, select, text

from sherlock import db, jobs, services
from sherlock.agents import timeline
from sherlock.agents.base import AgentContext
from sherlock.agents.orchestrator import run_job
from sherlock.db import session_scope
from sherlock.models import Citation, Job, TimelineEvent, User
from sherlock.security import hash_password


def _setup_case(n_files=2):
    with session_scope() as s:
        u = User(email="w@x.io", name="W", role="investigator", password_hash=hash_password("x" * 12))
        s.add(u)
        s.flush()
        case = services.create_case(s, u, "wf")
        evs = [services.ingest(s, case, u, io.BytesIO(f"file {i}: the gate was opened\n".encode()), f"f{i}.txt")
               for i in range(n_files)]
        return u.id, case.id, [e.id for e in evs]


def _add_event(s, cid, jid, eid, ts, desc):
    te = TimelineEvent(case_id=cid, job_id=jid, when_text=ts, ts=ts, precision="minute", description=desc,
                       agent="document", origin="content", confidence=0.6,
                       confidence_factors=[{"name": "base_prior", "multiplier": 0.6, "reason": "prior"}])
    s.add(te)
    s.flush()
    s.add(Citation(case_id=cid, owner_type="event", owner_id=te.id, evidence_id=eid,
                   location={"char_start": 0, "char_end": 10}, quote=desc, agent="document", confidence=0.6))
    return te.id


def _event_state(jid):
    with session_scope() as s:
        evs = s.scalars(select(TimelineEvent).where(TimelineEvent.job_id == jid).order_by(TimelineEvent.ts)).all()
        return [(e.confidence, [x["name"] for x in e.confidence_factors],
                 sum(1 for x in e.flags if x.startswith("conflict:")), bool(e.group_id)) for e in evs]


def test_timeline_retry_is_idempotent():
    """A retry after the mid-run commit must not apply corroboration or conflict flags twice."""
    _, cid, (e1, e2) = _setup_case()
    jid = "job-timeline-retry"
    with session_scope() as s:
        # corroborating pair (same day, same wording, independent files)
        _add_event(s, cid, jid, e1, "2026-03-01T22:10", "north gate opened by guard")
        _add_event(s, cid, jid, e2, "2026-03-01T22:15", "north gate opened by guard")
        # conflicting pair (same wording, different days, independent files)
        _add_event(s, cid, jid, e1, "2026-04-01T09:00", "truck left warehouse loaded")
        _add_event(s, cid, jid, e2, "2026-04-03T09:00", "truck left warehouse loaded")
    ctx = AgentContext(case_id=cid, job_id=jid, llm=None, capabilities={})
    out1 = timeline.run(ctx)
    first = _event_state(jid)
    out2 = timeline.run(ctx)      # what _run_agent does on retry
    second = _event_state(jid)

    assert out1.metrics["corroborated_events"] == 2 and out1.metrics["conflicts"] == 1
    assert out2.metrics == out1.metrics
    assert first == second
    corroborated = [st for st in second if "corroborated" in st[1]]
    assert len(corroborated) == 2 and all(st[1].count("corroborated") == 1 for st in corroborated)
    assert corroborated[0][0] == round(0.6 * 1.1, 3)
    assert sum(st[2] for st in second) == 2, "one conflict flag on each side, not duplicated"


def _job(cid, uid, **kw):
    with session_scope() as s:
        j = Job(case_id=cid, created_by=uid, **kw)
        s.add(j)
        s.flush()
        return j.id


def test_recover_stale_leaves_live_jobs_alone():
    uid, cid, _ = _setup_case(1)
    now = datetime.now(timezone.utc)
    old = now - timedelta(seconds=jobs.STALE_AFTER_S + 60)
    live = _job(cid, uid, status="running", started_at=old, heartbeat_at=now, attempts=1)
    crashed = _job(cid, uid, status="running", started_at=old, heartbeat_at=old, attempts=1)
    crashed_twice = _job(cid, uid, status="running", started_at=old, heartbeat_at=old, attempts=2)
    legacy = _job(cid, uid, status="running", started_at=old)   # from before the heartbeat column
    done = _job(cid, uid, status="done", started_at=old, heartbeat_at=old, attempts=1)

    assert jobs.recover_stale() == 3
    with session_scope() as s:
        st = {j.id: (j.status, j.worker_id, j.heartbeat_at) for j in s.scalars(select(Job))}
    assert st[live][0] == "running"
    assert st[crashed][:3] == ("queued", "", None)
    assert st[crashed_twice][0] == "failed"
    assert st[legacy][0] == "queued"
    assert st[done][0] == "done"


def test_heartbeat_refreshes_and_stops():
    uid, cid, _ = _setup_case(1)
    old = datetime.now(timezone.utc) - timedelta(hours=1)
    jid = _job(cid, uid, status="running", started_at=old, heartbeat_at=old, worker_id=jobs.WORKER_ID)
    with jobs.heartbeat(jid, interval=0.05):
        time.sleep(0.3)
    assert jobs.recover_stale() == 0, "a job with a running heartbeat is not stale"
    with session_scope() as s:
        hb = s.get(Job, jid).heartbeat_at
    assert hb.replace(tzinfo=timezone.utc) > old.replace(tzinfo=timezone.utc) + timedelta(minutes=59)


def test_run_job_records_attempts_and_owner():
    uid, cid, _ = _setup_case(1)
    with session_scope() as s:
        jid = services.enqueue_analysis(s, s.get(services.Case, cid), s.get(User, uid)).id
    assert jobs.claim_next() == jid
    assert run_job(jid) == "done"
    with session_scope() as s:
        j = s.get(Job, jid)
        assert (j.status, j.attempts, j.worker_id) == ("done", 1, jobs.WORKER_ID)
        assert j.stage == "complete"


def test_run_job_missing_job_or_case():
    assert run_job("does-not-exist") == "failed"
    uid, cid, _ = _setup_case(1)
    jid = _job(cid, uid, status="queued")
    with session_scope() as s:   # case row gone but job row left behind (no FK cascade)
        s.execute(text("PRAGMA foreign_keys=OFF"))
        s.execute(text("DELETE FROM cases WHERE id = :c"), {"c": cid})
    assert run_job(jid) == "failed"
    with session_scope() as s:
        j = s.get(Job, jid)
        assert j.status == "failed" and "no longer exists" in j.error


def test_old_database_gets_new_job_columns():
    eng = db.get_engine()
    with eng.begin() as conn:
        for col in ("worker_id", "heartbeat_at", "attempts"):
            conn.execute(text(f"ALTER TABLE jobs DROP COLUMN {col}"))
    assert "attempts" not in {c["name"] for c in inspect(eng).get_columns("jobs")}
    db.init_db()
    assert {"worker_id", "heartbeat_at", "attempts"} <= {c["name"] for c in inspect(eng).get_columns("jobs")}
    db.init_db()   # second run is a no-op


def test_openai_compat_retries_provider_json_validation_failure():
    """Groq answers HTTP 400 json_validate_failed when the model emits broken JSON; that is
    retried (finally without the strict schema format) instead of failing the extraction."""
    from pydantic import BaseModel

    from sherlock.llm import OpenAICompatLLM, ProviderError

    class Out(BaseModel):
        names: list[str]

    llm = OpenAICompatLLM("https://example.invalid/v1", "k", "m")
    sent = []

    def fake_request(method, path, body):
        sent.append(body)
        if len(sent) < 3:
            raise ProviderError(400, '{"error":{"message":"Failed to generate JSON.","code":"json_validate_failed"}}')
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"names": ["A"]}'}}]}

    llm._request = fake_request
    assert llm._parse("sys", [{"type": "text", "text": "x"}], Out, 100).names == ["A"]
    assert [b.get("response_format", {}).get("type") for b in sent] == ["json_schema", "json_schema", "json_object"]
    assert sent[1]["temperature"] > 0
    assert llm.json_mode == "json_schema", "a bad generation must not permanently downgrade the mode"


def test_openai_compat_repairs_stray_character_locally():
    """Groq returns the rejected output in failed_generation; a single stray character is
    repaired locally (schema-validated) instead of spending another request."""
    import json as _json

    from pydantic import BaseModel

    from sherlock.llm import OpenAICompatLLM, ProviderError

    class Out(BaseModel):
        names: list[str]

    llm = OpenAICompatLLM("https://example.invalid/v1", "k", "m")
    sent = []
    detail = _json.dumps({"error": {"message": "Failed to generate JSON.", "code": "json_validate_failed",
                                    "failed_generation": '{?"names": ["A", "B"]}'}})

    def fake_request(method, path, body):
        sent.append(body)
        raise ProviderError(400, detail)

    llm._request = fake_request
    assert llm._parse("sys", [{"type": "text", "text": "x"}], Out, 100).names == ["A", "B"]
    assert len(sent) == 1


def test_repair_failed_generation_refuses_unsafe_fixes():
    import json as _json

    from pydantic import BaseModel

    from sherlock.llm import _repair_failed_generation

    class Out(BaseModel):
        names: list[str]

    def d(gen):
        return _json.dumps({"error": {"code": "json_validate_failed", "failed_generation": gen}})

    assert _repair_failed_generation(d('{"names": ["A"'), Out) is None          # truncated: no guessing
    assert _repair_failed_generation(d('{"other": 1}'), Out) is None           # wrong schema
    assert _repair_failed_generation("not json", Out) is None
    assert _repair_failed_generation(d('{"names": ["A"]}'), Out).names == ["A"]


def test_dense_single_segment_is_split_with_correct_offsets():
    """A single segment too dense for one answer is split at a line break; citations keep
    pointing at the right characters of the original file."""
    from sherlock.agents.base import EvidenceRef
    from sherlock.agents.textanalysis import XOut, llm_extract
    from sherlock.llm import TruncatedOutput
    from sherlock.schemas import AgentOutput, Location, Segment

    rows = [f"2026-06-08T2{i % 10}:00:00,call,+91-90000-0000{i},Caller Number{i}" for i in range(40)]
    text = "\n".join(rows)
    seg = Segment(evidence_id="e1", seq=0, text=text, location=Location(char_start=100, char_end=100 + len(text)))

    class Fake:
        max_chunk_chars = 100000

        def text_block(self, t):
            return {"type": "text", "text": t}

        def parse(self, system, content, schema, max_tokens=None):
            body = content[0]["text"]
            if len(body) > 1500:
                raise TruncatedOutput("too long")
            last = [r for r in rows if r in body][-1]
            return XOut(entities=[], events=[], relations=[],
                        claims=[{"claim": "A call was made.", "quote": last, "speaker": "document", "hedged": False}])

    ev = EvidenceRef(id="e1", label="EV-0001", filename="calls.csv", sha256="x", mime="text/csv",
                     kind="document", storage_key="", meta={}, scan_status="")
    out = AgentOutput(agent="document")
    llm_extract(ev, [seg], out, Fake())
    assert not any("too dense" in w for w in out.warnings)
    assert out.findings, "the halves must be analysed"
    for fnd in out.findings:
        src = fnd.sources[0]
        q, loc = src.quote, src.location
        assert text[loc.char_start - 100:loc.char_end - 100] == q


def test_conflict_check_covers_all_items_in_batches():
    from sherlock.agents.timeline import _conflict_batches

    lines = [f"[S{i}] " + "x" * 90 for i in range(60)]      # ~5.8k chars
    assert _conflict_batches(lines[:5], 4000) == [list(range(5))]
    batches = _conflict_batches(lines, 4000)
    assert len(batches) > 1
    assert all(sum(len(lines[i]) + 1 for i in b) <= 4000 for b in batches)
    covered = {frozenset((a, b)) for bt in batches for a in bt for b in bt if a != b}
    assert all(frozenset((a, b)) in covered for a in range(60) for b in range(a + 1, 60)), "every pair compared"


def test_llm_conflict_between_statement_and_event_becomes_finding():
    """A denial (undated statement) contradicted by a dated record is reported with both citations,
    and the model sees the source file of every item."""
    from sherlock.models import Finding

    _, cid, (e1, e2) = _setup_case()
    jid = "job-llm-conflict"
    with session_scope() as s:
        ev_id = _add_event(s, cid, jid, e1, "2026-06-08T22:41", "van KA-1 recorded at the godown")
        fnd = Finding(case_id=cid, job_id=jid, fingerprint="fp1", agent="document", category="statement",
                      claim="The speaker did not go to the godown that night.", confidence=0.6)
        s.add(fnd)
        s.flush()
        s.add(Citation(case_id=cid, owner_type="finding", owner_id=fnd.id, evidence_id=e2,
                       location={"char_start": 0, "char_end": 10}, quote="did not go", agent="document",
                       confidence=0.6))

    seen = {}

    class Fake:
        max_chunk_chars = 12000

        def text_block(self, t):
            return {"type": "text", "text": t}

        def parse(self, system, content, schema, max_tokens=None):
            seen["text"] = content[0]["text"]
            return schema.model_validate({"analysis": "S1 denies; E1 places the van there.", "conflicts": [
                {"event_a": "S1", "event_b": "[E1]", "explanation": "Denial vs GPS record."},
                {"event_a": "S1", "event_b": "E9", "explanation": "unknown id, must be ignored"}]})

    ctx = AgentContext(case_id=cid, job_id=jid, llm=Fake(), capabilities={})
    out = timeline.run(ctx)
    assert "(f0.txt)" in seen["text"] and "(f1.txt)" in seen["text"]
    found = [x for x in out.findings if x.category == "contradiction"]
    assert len(found) == 1 and len(found[0].sources) == 2
    assert out.metrics["conflicts"] == 1
    with session_scope() as s:
        assert any(x.startswith("conflict:") for x in s.get(TimelineEvent, ev_id).flags)
