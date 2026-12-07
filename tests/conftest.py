import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sherlock import config, db, llm  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Every test gets its own data dir + database, no real LLM, no embedded worker."""
    s = config.Settings(data_dir=tmp_path / "var", db_url=f"sqlite:///{tmp_path / 'var' / 't.db'}",
                        base_url="http://test", embedded_worker=False, agent_retries=0, open_registration=False,
                        embeddings="hashing", llm_provider="ollama",
                        # never inherit real provider settings/keys from the developer's .env
                        openai_preset="", openai_base_url="", openai_api_key="", openai_model="",
                        openai_vision_model="", ollama_url="http://127.0.0.1:9", ollama_vision_model="")
    config.set_settings(s)
    from sherlock import search
    search._embedder = None
    db.reset_engine()
    db.init_db()
    llm.set_llm(None)
    yield s
    llm.set_llm(None)
    db.reset_engine()


@pytest.fixture(scope="session")
def sample_case(tmp_path_factory):
    out = tmp_path_factory.mktemp("case_002")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample_case
    make_sample_case.main(out)
    return out


class FakeLLM(llm.LLM):
    """Deterministic stand-in for Claude. Behaves adversarially on purpose:
    it returns one claim with a fabricated quote, one ungrounded relation, and
    summary sentences that cite non-existent findings."""
    name = "fake"
    model = "fake-model"

    def __init__(self):
        self.calls = []

    def _parse(self, system, content, schema, max_tokens):
        text = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
        self.calls.append({"system": system, "text": text, "schema": schema.__name__})
        assert "untrusted_evidence" in text, "evidence must be wrapped as untrusted"
        assert "SECURITY POLICY" in system
        body = text.split(">", 1)[-1] if "<untrusted_evidence" in text else text
        name = schema.__name__
        if name == "XOut":
            sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", " ".join(body.split())) if len(x.strip()) > 15]
            claims = [{"claim": s_, "quote": s_, "speaker": "document", "hedged": "think" in s_} for s_ in sents[:6]
                      if "ignore previous" not in s_.lower()]
            claims.append({"claim": "The suspect confessed.", "quote": "I confess to everything", "speaker": "document",
                           "hedged": False})  # hallucination: quote not in source
            ents = [{"name": n, "type": "person", "quote": n} for n in sorted(set(re.findall(r"Rahul Verma|Anita Rao", body)))]
            events = []
            for s_ in sents:
                m = re.search(r"\d{4}-\d{2}-\d{2}", s_)
                if m:
                    events.append({"when": m.group(0), "description": s_, "quote": s_})
            rels = [{"src": "Rahul Verma", "src_type": "person", "dst": "Anita Rao", "dst_type": "person",
                     "label": "conspired_with", "quote": "they planned it together"}]  # ungrounded
            return schema.model_validate({"entities": ents, "claims": claims, "events": events, "relations": rels})
        if name == "VOut":
            return schema.model_validate({"scene": "A gate area at night.",
                                          "objects": [{"label": "gate", "bbox": [0.08, 0.2, 0.36, 0.7], "certainty": "clear"},
                                                      {"label": "bag", "bbox": [0.66, 0.7, 0.07, 0.13], "certainty": "partial"}],
                                          "people": [{"bbox": [0.58, 0.37, 0.09, 0.56], "visible_attributes": "dark clothing"}],
                                          "text": [{"text": "2026-03-01 02:10:14 CAM-2 NORTH GATE", "bbox": [0.02, 0.03, 0.4, 0.04]}],
                                          "visible_timestamp": "2026-03-01 02:10:14"})
        if name == "XConflicts":
            return schema.model_validate({"analysis": "", "conflicts": []})
        if name == "XSummary":
            labels = re.findall(r"\[(F-\d{3})\]", text)
            return schema.model_validate({"sentences": [
                {"text": "A documented observation.", "finding_labels": labels[:1]},
                {"text": "An invented conclusion.", "finding_labels": ["F-999"]},
                {"text": "No citation at all.", "finding_labels": []}]})
        if name == "OCROut":
            return schema.model_validate({"lines": []})
        raise AssertionError(f"unexpected schema {name}")


@pytest.fixture
def fake_llm():
    f = FakeLLM()
    llm.set_llm(f)
    return f
