"""Slow work must not run while a session holds SQLite's write lock.

SQLite allows one writer. While one agent's transaction is open, every other agent's write
waits up to busy_timeout and then fails with "database is locked". Embedding segments with a
local model (e.g. Ollama bge-m3 on CPU) took 20-30 s and used to run inside persist()'s
transaction, which made the Evidence agent fail on case_004."""
import io
import sqlite3
import threading

import numpy as np

from sherlock import audit, search, services, store
from sherlock.db import session_scope
from sherlock.models import AuditEntry, User
from sherlock.schemas import AgentOutput, Segment


def test_persist_embeds_before_taking_the_write_lock(isolated):
    with session_scope() as s:
        user = User(email="a@example.org", name="a", role="admin", password_hash="x")
        s.add(user)
        s.flush()
        case = services.create_case(s, user, "c")
        ev = services.ingest(s, case, user, io.BytesIO(b"hello world\n"), "a.txt")
        case_id, ev_id = case.id, ev.id
    db_file = isolated.db_url.removeprefix("sqlite:///")
    could_write = []

    class ProbeEmbedder:
        name, dim = "probe", 4

        def embed(self, texts):
            # Another writer must get the lock right away while embeddings are computed.
            con = sqlite3.connect(db_file, timeout=0.5)
            try:
                con.execute("BEGIN IMMEDIATE")
                con.rollback()
                could_write.append(True)
            except sqlite3.OperationalError:
                could_write.append(False)
            finally:
                con.close()
            return np.ones((len(texts), 4), dtype=np.float32)

    search._embedder = ProbeEmbedder()
    out = AgentOutput(agent="document", segments=[Segment(evidence_id=ev_id, seq=i, text=f"segment {i}")
                                                  for i in range(3)])
    with session_scope() as s:
        counts = store.persist(s, case_id, "job-1", out)
    assert counts["segments"] == 3
    assert could_write == [True]


def test_parallel_audit_records_keep_one_chain(isolated):
    threads = [threading.Thread(target=audit.record, args=(f"t.{i}",), kwargs={"actor": "test"}) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with session_scope() as s:
        assert s.query(AuditEntry).count() == 20
        assert audit.verify_chain(s)["ok"]
