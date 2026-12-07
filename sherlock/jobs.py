"""Durable job queue backed by the `jobs` table.

The worker claims queued jobs atomically (UPDATE ... WHERE status='queued'), so
several worker processes can share one database. By default one worker thread
runs inside the API process (SHERLOCK_EMBEDDED_WORKER=1); for heavier loads run
`python -m sherlock.cli worker` separately and set SHERLOCK_EMBEDDED_WORKER=0.

Crash recovery: while a job runs, its process refreshes `jobs.heartbeat_at`
every HEARTBEAT_S seconds. A 'running' job whose heartbeat is older than
STALE_AFTER_S is treated as abandoned by a crashed process and re-queued, or
failed once it has been started MAX_ATTEMPTS times. Jobs that other live
workers are running keep a fresh heartbeat and are never touched.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

from sqlalchemy import func, select, update

from sherlock.db import session_scope
from sherlock.models import Job

log = logging.getLogger("sherlock.jobs")

HEARTBEAT_S = 10.0
STALE_AFTER_S = 120.0
RECOVER_EVERY_S = 60.0
MAX_ATTEMPTS = 2
WORKER_ID = f"{socket.gethostname()}:{os.getpid()}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def claim_next() -> str | None:
    with session_scope() as s:
        for job in s.scalars(select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(5)):
            now = _now()
            res = s.execute(update(Job).where(Job.id == job.id, Job.status == "queued")
                            .values(status="running", started_at=now, heartbeat_at=now, worker_id=WORKER_ID))
            if res.rowcount == 1:
                return job.id
    return None


@contextmanager
def heartbeat(job_id: str, interval: float = HEARTBEAT_S) -> Iterator[None]:
    """Keep `heartbeat_at` fresh for as long as the job runs in this process."""
    stop = threading.Event()

    def beat() -> bool:
        try:
            with session_scope() as s:
                res = s.execute(update(Job).where(Job.id == job_id, Job.worker_id == WORKER_ID,
                                                  Job.status == "running").values(heartbeat_at=_now()))
                return res.rowcount == 1
        except Exception as e:  # a missed beat is fine; the next one retries
            log.warning("heartbeat for job %s failed: %s", job_id, e)
            return True

    def loop() -> None:
        while not stop.wait(interval):
            if not beat():
                log.warning("job %s is no longer owned by this worker; stopping heartbeat", job_id)
                return

    t = threading.Thread(target=loop, name=f"heartbeat-{job_id[:8]}", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=5)


def recover_stale(stale_after: float = STALE_AFTER_S) -> int:
    """Re-queue (or fail, after MAX_ATTEMPTS starts) jobs whose process stopped sending heartbeats."""
    cutoff = _now() - timedelta(seconds=stale_after)
    last_seen = func.coalesce(Job.heartbeat_at, Job.started_at, Job.created_at)
    n = 0
    with session_scope() as s:
        for job in s.scalars(select(Job).where(Job.status == "running", last_seen < cutoff)):
            if (job.attempts or 0) >= MAX_ATTEMPTS:
                job.status, job.finished_at = "failed", _now()
                job.error = f"interrupted {job.attempts} times (worker stopped responding)"
                job.stage = "failed after repeated interruptions"
            else:
                job.status, job.stage = "queued", "requeued after interruption"
            job.worker_id, job.heartbeat_at = "", None
            n += 1
            log.warning("job %s had no heartbeat since %s: %s", job.id, cutoff, job.status)
    return n


def run_once() -> bool:
    from sherlock.agents.orchestrator import run_job
    jid = claim_next()
    if not jid:
        return False
    log.info("running job %s", jid)
    run_job(jid)
    return True


def work(stop: threading.Event, poll_s: float = 1.0) -> None:
    """Worker loop: run queued jobs and periodically recover abandoned ones."""
    next_recover = 0.0
    while not stop.is_set():
        try:
            now = _now().timestamp()
            if now >= next_recover:
                recover_stale()
                next_recover = now + RECOVER_EVERY_S
            if not run_once():
                stop.wait(poll_s)
        except Exception:  # never let the worker die
            log.exception("worker loop error")
            stop.wait(poll_s)


class Worker:
    def __init__(self, poll_s: float = 1.0):
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        self._t = threading.Thread(target=work, args=(self._stop, self.poll_s), name="sherlock-worker",
                                   daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
