"""Tamper-evident audit log. Each entry stores sha256(prev_hash + canonical entry),
so editing or deleting any row breaks the chain from that point on."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from sherlock.models import AuditEntry

log = logging.getLogger("sherlock.audit")
_lock = threading.Lock()
GENESIS = "0" * 64


def _digest(prev: str, ts: str, actor: str, user_id, case_id, action, target_type, target_id, details) -> str:
    body = json.dumps([prev, ts, actor, user_id, case_id, action, target_type, target_id, details],
                      sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def record(action: str, *, actor: str, user_id: str | None = None, case_id: str | None = None,
           target_type: str = "", target_id: str = "", details: dict | None = None) -> None:
    """Write one audit entry in its own transaction (so it is kept even if the caller rolls back)."""
    from sherlock.db import new_session
    details = json.loads(json.dumps(details or {}, default=str))
    with _lock:
        s = new_session()
        try:
            last = s.scalars(select(AuditEntry).order_by(AuditEntry.id.desc()).limit(1)).first()
            prev = last.hash if last else GENESIS
            ts = datetime.now(timezone.utc).isoformat()
            entry = AuditEntry(ts=ts, user_id=user_id, actor=actor, case_id=case_id, action=action,
                               target_type=target_type, target_id=target_id, details=details,
                               prev_hash=prev,
                               hash=_digest(prev, ts, actor, user_id, case_id, action, target_type,
                                            target_id, details))
            s.add(entry)
            s.commit()
        finally:
            s.close()
    log.info("audit %s actor=%s case=%s target=%s:%s", action, actor, case_id, target_type, target_id)


def verify_chain(s: Session) -> dict:
    prev, n = GENESIS, 0
    for e in s.scalars(select(AuditEntry).order_by(AuditEntry.id)):
        expected = _digest(prev, e.ts, e.actor, e.user_id, e.case_id, e.action, e.target_type,
                           e.target_id, e.details)
        if e.prev_hash != prev or e.hash != expected:
            return {"ok": False, "entries_checked": n, "broken_at_id": e.id}
        prev, n = e.hash, n + 1
    return {"ok": True, "entries_checked": n}
