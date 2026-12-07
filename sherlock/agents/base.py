"""Shared agent context: read access to the case's evidence and the shared store."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence, TypeVar

from sqlalchemy import select, update

from sherlock import storage
from sherlock.db import new_session, session_scope
from sherlock.models import AgentRun, EvidenceItem
from sherlock.schemas import AgentOutput, Location, SourceRef

log = logging.getLogger("sherlock.agents")
T = TypeVar("T")


@dataclass
class EvidenceRef:
    id: str
    label: str
    filename: str
    sha256: str
    mime: str
    kind: str
    storage_key: str
    meta: dict
    scan_status: str

    @property
    def path(self) -> Path:
        return storage.path_for_key(self.storage_key)

    def src(self, quote: str = "", **loc) -> SourceRef:
        return SourceRef(evidence_id=self.id, location=Location(**loc), quote=quote)


@dataclass
class AgentContext:
    case_id: str
    job_id: str
    llm: object | None
    capabilities: dict
    question: str = ""
    upstream_status: dict = field(default_factory=dict)  # agent -> done|failed|skipped
    run_id: str = ""          # AgentRun row that receives live progress ("" = not reported)
    workers: int = 1          # items analysed concurrently by agents that support it
    _done: int = 0
    _total: int = 0
    _last_write: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ------------------------------------------------------------ live progress
    def set_total(self, total: int, detail: str = "") -> None:
        with self._lock:
            self._total, self._done = max(0, total), 0
        self._write(detail, force=True)

    def advance(self, n: int = 1, detail: str = "") -> None:
        with self._lock:
            self._done = min(self._done + n, self._total) if self._total else self._done + n
        self._write(detail, force=True)

    def note(self, detail: str) -> None:
        """Say what the agent is doing right now (throttled to one write per 0.5 s)."""
        self._write(detail)

    def _write(self, detail: str = "", force: bool = False) -> None:
        if not self.run_id:
            return
        now = time.monotonic()
        with self._lock:
            if not force and now - self._last_write < 0.5:
                return
            self._last_write = now
            values = {"done_units": self._done, "total_units": self._total,
                      "updated_at": datetime.now(timezone.utc)}
        if detail:
            values["detail"] = detail[:300]
        try:
            with session_scope() as s:
                s.execute(update(AgentRun).where(AgentRun.id == self.run_id).values(**values))
        except Exception as e:  # progress is best effort; never fail the analysis over it
            log.debug("progress write failed: %s", e)

    def bind_thread(self) -> None:
        """Route rate-limit waits of LLM calls made on this thread into this agent's progress note."""
        from sherlock import llm
        llm.set_wait_listener(self.note)

    def map(self, items: Sequence[T], fn: Callable[[T], AgentOutput], label: Callable[[T], str]) -> list[AgentOutput]:
        """Run `fn` on each item, `self.workers` at a time, reporting progress per item.
        Each call returns its own AgentOutput, so threads never share mutable output; results
        come back in input order, which keeps the merged output deterministic."""
        def one(item: T) -> AgentOutput:
            self.bind_thread()
            self.note(f"analysing {label(item)}")
            try:
                return fn(item)
            finally:
                self.advance(detail=f"finished {label(item)}")

        if self.workers <= 1 or len(items) <= 1:
            return [one(i) for i in items]
        with ThreadPoolExecutor(max_workers=min(self.workers, len(items)), thread_name_prefix="agent") as pool:
            return list(pool.map(one, items))

    def evidence(self, kinds: tuple[str, ...] | None = None) -> list[EvidenceRef]:
        with new_session() as s:
            rows = s.scalars(select(EvidenceItem).where(EvidenceItem.case_id == self.case_id)
                             .order_by(EvidenceItem.label)).all()
            out = []
            for e in rows:
                if e.scan_status == "infected":
                    continue  # quarantined: never opened by analysis
                if kinds and e.kind not in kinds:
                    continue
                out.append(EvidenceRef(e.id, e.label, e.original_filename, e.sha256, e.mime, e.kind,
                                       e.storage_key, dict(e.meta or {}), e.scan_status))
            return out


def merge(out: AgentOutput, parts: list[AgentOutput]) -> AgentOutput:
    """Fold per-item outputs (from AgentContext.map) into one agent output."""
    for p in parts:
        out.findings += p.findings
        out.entities += p.entities
        out.relations += p.relations
        out.events += p.events
        out.segments += p.segments
        out.warnings += p.warnings
        out.metrics.update(p.metrics)
    return out
