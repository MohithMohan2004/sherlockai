"""Live progress, parallel agents, the image token estimate and the model-answer cache."""
from pydantic import BaseModel
from sqlalchemy import select

from sherlock import llm
from sherlock.db import session_scope
from sherlock.models import AgentRun

from test_pipeline import findings, run_case


def test_agents_report_units_and_parallel_run_matches_serial(sample_case, fake_llm, monkeypatch):
    from sherlock import config
    from sherlock import services
    from sherlock.agents.orchestrator import run_job
    from sherlock.models import Case, User
    monkeypatch.setattr(config.get_settings(), "analysis_workers", 1)
    cid, jid1, st1 = run_case(sample_case)
    serial = sorted(f.claim for f in findings(jid1))
    monkeypatch.setattr(config.get_settings(), "analysis_workers", 4)
    with session_scope() as s:
        jid4 = services.enqueue_analysis(s, s.get(Case, cid), s.scalars(select(User)).first()).id
    st4 = run_job(jid4)
    assert st1 == st4 == "done"
    with session_scope() as s:
        runs = {r.agent: r for r in s.scalars(select(AgentRun).where(AgentRun.job_id == jid4))}
        assert runs["media"].total_units == runs["media"].done_units == 3      # 2 images + 1 video
        assert runs["document"].total_units == runs["document"].done_units == 3
        assert runs["evidence"].total_units == 6
        assert runs["media"].updated_at is not None and runs["media"].detail
    # same findings regardless of concurrency (order-independent comparison)
    assert serial == sorted(f.claim for f in findings(jid4))


def test_image_tokens_are_not_counted_as_base64_text():
    big_image = "A" * 400_000  # ~300 KB of base64
    body = {"max_tokens": 900, "messages": [
        {"role": "system", "content": "describe"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + big_image}},
                                     {"type": "text", "text": "x" * 400}]}]}
    est = llm._estimate_tokens(body)
    assert est < 3000, est   # was ~100k before, which used up a 7k tokens/minute budget per image


class Out(BaseModel):
    value: int


class CountingLLM(llm.LLM):
    name, model, cacheable = "counting", "m", True

    def __init__(self):
        self.calls = 0

    def _parse(self, system, content, schema, max_tokens):
        self.calls += 1
        return schema(value=self.calls)


def test_model_answers_are_cached_on_disk():
    m = CountingLLM()
    a = m.parse("sys", [m.text_block("same input")], Out)
    b = m.parse("sys", [m.text_block("same input")], Out)
    c = m.parse("sys", [m.text_block("other input")], Out)
    assert (a.value, b.value, c.value) == (1, 1, 2) and m.calls == 2


def test_wait_listener_gets_rate_limit_notes():
    seen = []
    llm.set_wait_listener(seen.append)
    try:
        o = llm.OpenAICompatLLM("http://127.0.0.1:9", "k", "m", rpm=6000)
        o._next_slot = __import__("time").monotonic() + 2.5
        o._throttle()
    finally:
        llm.set_wait_listener(None)
    assert seen and "request limit" in seen[0]
