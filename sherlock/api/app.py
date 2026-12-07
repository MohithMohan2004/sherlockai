"""HTTP API + static web UI.

Auth: opaque session token in an HttpOnly, SameSite=Strict cookie (or Bearer header for
API clients). State-changing cookie-authenticated requests must send the header
`X-Sherlock-CSRF: 1` (a custom header cannot be sent cross-site without CORS, and
CORS is not enabled).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from sherlock import audit, capabilities, exports, search, services, storage
from sherlock.config import get_settings
from sherlock.confidence import calibration_report
from sherlock.db import init_db, new_session
from sherlock.models import (AgentRun, AuditEntry, Case, CaseMember, Citation, Entity, EvidenceItem, Finding,
                             Job, Relationship, Report, Review, TextSegment, TimelineEvent, User)
from sherlock.report import build_report, evidence_link
from sherlock.schemas import Location
from sherlock.security import (check_password, create_session, hash_password, revoke, user_for_token,
                               validate_password)
from sherlock.services import ServiceError, require_case
from sherlock.store import apply_review, citations_for

log = logging.getLogger("sherlock.api")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
COOKIE = "sherlock_session"
INLINE_MIMES = ("application/pdf", "image/", "video/", "audio/", "text/plain")

_worker = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _worker
    init_db()
    if get_settings().embedded_worker:
        from sherlock.jobs import Worker
        _worker = Worker()
        _worker.start()
    yield
    if _worker:
        _worker.stop()


app = FastAPI(title="Sherlock AI", version="0.2.0", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    if not request.url.path.startswith("/api/"):
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' https://cdnjs.cloudflare.com; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; media-src 'self'; frame-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'self'")
    return resp


@app.exception_handler(ServiceError)
async def _svc_err(request: Request, exc: ServiceError):
    return JSONResponse({"detail": exc.msg}, status_code=exc.status)


# ----------------------------------------------------------------- deps
def db():
    s = new_session()
    try:
        yield s
    finally:
        s.close()


def current_user(request: Request, s: Session = Depends(db)) -> User:
    token = request.cookies.get(COOKIE)
    via_cookie = bool(token)
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token, via_cookie = auth[7:].strip(), False
    user = user_for_token(s, token or "")
    if not user:
        raise HTTPException(401, "not authenticated")
    if via_cookie and request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-sherlock-csrf") != "1":
        raise HTTPException(403, "missing CSRF header")
    s.commit()
    return user


def admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "admin only")
    return user


# ----------------------------------------------------------------- auth
class Creds(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=200)


class Register(Creds):
    name: str = Field(default="", max_length=200)


_failures: dict[str, list[float]] = defaultdict(list)


def _throttle(key: str) -> None:
    now = time.time()
    _failures[key] = [t for t in _failures[key] if now - t < 300]
    if len(_failures[key]) >= 5:
        raise HTTPException(429, "too many failed attempts; try again in a few minutes")


def _set_cookie(resp: Response, token: str) -> None:
    resp.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=get_settings().secure_cookies,
                    max_age=get_settings().session_hours * 3600, path="/")


def user_dict(u: User) -> dict:
    return {"id": u.id, "email": u.email, "name": u.name, "role": u.role}


@app.post("/api/auth/register")
def register(body: Register, response: Response, s: Session = Depends(db)):
    first = (s.scalar(select(func.count()).select_from(User).where(User.email != "cli@localhost")) or 0) == 0
    if not first and not get_settings().open_registration:
        raise HTTPException(403, "registration is closed; ask an administrator for an account")
    if err := validate_password(body.password):
        raise HTTPException(400, err)
    email = body.email.strip().lower()
    if "@" not in email or s.scalars(select(User).where(User.email == email)).first():
        raise HTTPException(400, "invalid or already registered email")
    u = User(email=email, name=body.name.strip() or email, password_hash=hash_password(body.password),
             role="admin" if first else "investigator")
    s.add(u)
    s.flush()
    token = create_session(s, u)
    s.commit()
    audit.record("user.registered", actor=email, user_id=u.id, details={"role": u.role})
    _set_cookie(response, token)
    return user_dict(u)


@app.post("/api/auth/login")
def login(body: Creds, request: Request, response: Response, s: Session = Depends(db)):
    email = body.email.strip().lower()
    key = f"{email}|{request.client.host if request.client else ''}"
    _throttle(key)
    u = s.scalars(select(User).where(User.email == email)).first()
    if not u or not u.active or not check_password(body.password, u.password_hash):
        _failures[key].append(time.time())
        audit.record("auth.login_failed", actor=email, details={"ip": request.client.host if request.client else ""})
        raise HTTPException(401, "invalid credentials")
    token = create_session(s, u)
    s.commit()
    audit.record("auth.login", actor=email, user_id=u.id)
    _set_cookie(response, token)
    return user_dict(u)


@app.post("/api/auth/logout")
def logout(request: Request, response: Response, user: User = Depends(current_user), s: Session = Depends(db)):
    revoke(s, request.cookies.get(COOKIE, ""))
    s.commit()
    response.delete_cookie(COOKIE, path="/")
    audit.record("auth.logout", actor=user.email, user_id=user.id)
    return {"ok": True}


@app.get("/api/auth/me")
def me(user: User = Depends(current_user)):
    return user_dict(user)


@app.get("/api/auth/status")
def auth_status(s: Session = Depends(db)):
    n = s.scalar(select(func.count()).select_from(User).where(User.email != "cli@localhost")) or 0
    return {"needs_setup": n == 0, "open_registration": get_settings().open_registration}


class NewUser(Register):
    role: Literal["admin", "investigator", "reviewer"] = "investigator"


@app.post("/api/users")
def create_user(body: NewUser, user: User = Depends(admin), s: Session = Depends(db)):
    if err := validate_password(body.password):
        raise HTTPException(400, err)
    email = body.email.strip().lower()
    if s.scalars(select(User).where(User.email == email)).first():
        raise HTTPException(400, "email already registered")
    u = User(email=email, name=body.name or email, role=body.role, password_hash=hash_password(body.password))
    s.add(u)
    s.commit()
    audit.record("user.created", actor=user.email, user_id=user.id, target_type="user", target_id=u.id,
                 details={"email": email, "role": body.role})
    return user_dict(u)


@app.get("/api/users")
def list_users(user: User = Depends(admin), s: Session = Depends(db)):
    return [user_dict(u) for u in s.scalars(select(User).where(User.email != "cli@localhost"))]


# ----------------------------------------------------------------- system
@app.get("/api/health")
def health():
    return {"ok": True, "capabilities": capabilities.detect()}


@app.get("/api/audit/verify")
def audit_verify(user: User = Depends(admin), s: Session = Depends(db)):
    return audit.verify_chain(s)


@app.get("/api/calibration")
def calibration(user: User = Depends(current_user), s: Session = Depends(db)):
    """Reviewer decisions vs. predicted confidence, for re-tuning the priors."""
    pairs = [(r.confidence_at_review, r.action in ("approve", "edit"))
             for r in s.scalars(select(Review).where(Review.action.in_(("approve", "reject", "edit"))))]
    return {"n_reviews": len(pairs), "buckets": calibration_report(pairs)}


# ----------------------------------------------------------------- cases
class NewCase(BaseModel):
    title: str = Field(max_length=300)
    description: str = Field(default="", max_length=5000)
    question: str = Field(default="", max_length=2000)


def case_dict(s: Session, c: Case, user: User) -> dict:
    n_ev = s.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.case_id == c.id))
    last = s.scalars(select(Job).where(Job.case_id == c.id).order_by(Job.created_at.desc()).limit(1)).first()
    return {"id": c.id, "title": c.title, "description": c.description, "question": c.question,
            "status": c.status, "created_at": c.created_at.isoformat(), "evidence_count": n_ev,
            "my_role": services.case_role(s, user, c.id),
            "last_job": job_dict(last) if last else None}


@app.get("/api/cases")
def list_cases(user: User = Depends(current_user), s: Session = Depends(db)):
    q = select(Case).order_by(Case.created_at.desc())
    if user.role != "admin":
        q = q.join(CaseMember, CaseMember.case_id == Case.id).where(CaseMember.user_id == user.id)
    return [case_dict(s, c, user) for c in s.scalars(q)]


@app.post("/api/cases")
def new_case(body: NewCase, user: User = Depends(current_user), s: Session = Depends(db)):
    c = services.create_case(s, user, body.title, body.description, body.question)
    s.commit()
    audit.record("case.created", actor=user.email, user_id=user.id, case_id=c.id, target_type="case",
                 target_id=c.id, details={"title": c.title})
    return case_dict(s, c, user)


@app.get("/api/cases/{case_id}")
def get_case(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    c = require_case(s, user, case_id)
    audit.record("case.viewed", actor=user.email, user_id=user.id, case_id=case_id, target_type="case", target_id=case_id)
    d = case_dict(s, c, user)
    d["members"] = [{"user": user_dict(s.get(User, m.user_id)), "role": m.role}
                    for m in s.scalars(select(CaseMember).where(CaseMember.case_id == case_id))]
    return d


class PatchCase(BaseModel):
    title: str | None = Field(default=None, max_length=300)
    description: str | None = Field(default=None, max_length=5000)
    question: str | None = Field(default=None, max_length=2000)
    status: Literal["open", "closed"] | None = None


@app.patch("/api/cases/{case_id}")
def patch_case(case_id: str, body: PatchCase, user: User = Depends(current_user), s: Session = Depends(db)):
    c = require_case(s, user, case_id, "investigator")
    changes = body.model_dump(exclude_none=True)
    for k, v in changes.items():
        setattr(c, k, v)
    s.commit()
    audit.record("case.updated", actor=user.email, user_id=user.id, case_id=case_id, target_type="case",
                 target_id=case_id, details=changes)
    return case_dict(s, c, user)


class Member(BaseModel):
    email: str
    role: Literal["investigator", "reviewer", "viewer"] = "investigator"


@app.post("/api/cases/{case_id}/members")
def add_member(case_id: str, body: Member, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id, "owner")
    u = s.scalars(select(User).where(User.email == body.email.strip().lower())).first()
    if not u:
        raise HTTPException(404, "no such user")
    m = s.get(CaseMember, (case_id, u.id)) or CaseMember(case_id=case_id, user_id=u.id)
    m.role = body.role
    s.add(m)
    s.commit()
    audit.record("case.member_set", actor=user.email, user_id=user.id, case_id=case_id, target_type="user",
                 target_id=u.id, details={"role": body.role})
    return {"ok": True}


# ----------------------------------------------------------------- evidence
def evidence_dict(e: EvidenceItem) -> dict:
    m = e.meta or {}
    return {"id": e.id, "label": e.label, "filename": e.original_filename, "sha256": e.sha256, "size": e.size,
            "mime": e.mime, "kind": e.kind, "scan_status": e.scan_status, "uploaded_at": e.uploaded_at.isoformat(),
            "flags": m.get("forensic_flags", []), "metadata": m.get("extracted", {}),
            "integrity_ok": (m.get("extracted") or {}).get("integrity_ok"),
            "parent_id": m.get("parent_id"), "parent_label": m.get("parent_label"),
            "derived_from": m.get("derived_from"), "member_path": m.get("member_path"),
            "children": m.get("children", []), "skipped_children": m.get("skipped_children", [])}


@app.post("/api/cases/{case_id}/evidence")
async def upload(case_id: str, request: Request, files: list[UploadFile] = File(...),
                 user: User = Depends(current_user), s: Session = Depends(db)):
    case = require_case(s, user, case_id, "investigator")
    limit = get_settings().max_upload_mb * 1024 * 1024
    if int(request.headers.get("content-length") or 0) > limit * max(1, len(files)) + 1024 * 1024:
        raise HTTPException(413, "upload too large")
    if len(files) > 200:
        raise HTTPException(400, "at most 200 files per request")
    results, created = [], []
    for uf in files:
        try:
            evs = await run_in_threadpool(services.ingest_with_children, s, case, user, uf.file,
                                          uf.filename or "unnamed")
            s.commit()
            created += evs
            results.append({"filename": uf.filename, "ok": True, "evidence": evidence_dict(evs[0]),
                            "extracted": [evidence_dict(x) for x in evs[1:]]})
        except ServiceError as e:
            s.rollback()
            results.append({"filename": uf.filename, "ok": False, "error": e.msg})
            audit.record("evidence.rejected", actor=user.email, user_id=user.id, case_id=case_id,
                         details={"filename": storage.sanitize_filename(uf.filename or ""), "reason": e.msg})
        finally:
            await uf.close()
    for ev in created:
        services.audit_upload(user, ev)
    return {"results": results}


@app.get("/api/cases/{case_id}/evidence")
def list_evidence(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    return [evidence_dict(e) for e in s.scalars(select(EvidenceItem).where(EvidenceItem.case_id == case_id)
                                                .order_by(EvidenceItem.label))]


def _evidence(s: Session, user: User, case_id: str, evidence_id: str) -> EvidenceItem:
    require_case(s, user, case_id)
    e = s.get(EvidenceItem, evidence_id)
    if not e or e.case_id != case_id:
        raise HTTPException(404, "evidence not found")
    return e


@app.get("/api/cases/{case_id}/evidence/{evidence_id}")
def get_evidence(case_id: str, evidence_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    e = _evidence(s, user, case_id, evidence_id)
    d = evidence_dict(e)
    d["metadata_full"] = e.meta
    return d


@app.get("/api/cases/{case_id}/evidence/{evidence_id}/content")
def evidence_content(case_id: str, evidence_id: str, request: Request, download: bool = False,
                     user: User = Depends(current_user), s: Session = Depends(db)):
    e = _evidence(s, user, case_id, evidence_id)
    if e.scan_status == "infected":
        raise HTTPException(403, "file is quarantined (malware scan)")
    path = storage.path_for_key(e.storage_key)
    rng = request.headers.get("range", "")
    if not rng or rng.startswith("bytes=0-"):  # one audit entry per view, not per video chunk
        audit.record("evidence.downloaded" if download else "evidence.viewed", actor=user.email, user_id=user.id,
                     case_id=case_id, target_type="evidence", target_id=e.id, details={"sha256": e.sha256})
    # Never let the browser render evidence as active content: HTML is served as plain text.
    mime = e.mime if e.mime.startswith(INLINE_MIMES) else "application/octet-stream"
    if e.mime in ("text/html", "message/rfc822"):
        mime = "text/plain"
    inline = not download and mime.startswith(INLINE_MIMES)
    headers = {"Cache-Control": "private, no-store", "X-Evidence-SHA256": e.sha256}
    if mime != "application/pdf":  # Chrome refuses to render PDFs under a sandbox CSP
        headers["Content-Security-Policy"] = "sandbox; default-src 'none'; img-src 'self'; media-src 'self'"
    return FileResponse(path, media_type=mime + ("; charset=utf-8" if mime == "text/plain" else ""),
                        filename=e.original_filename, content_disposition_type="inline" if inline else "attachment",
                        headers=headers)


@app.get("/api/cases/{case_id}/evidence/{evidence_id}/segments")
def evidence_segments(case_id: str, evidence_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    _evidence(s, user, case_id, evidence_id)
    return [{"seq": g.seq, "text": g.text, "source_kind": g.source_kind, "location": g.location}
            for g in s.scalars(select(TextSegment).where(TextSegment.evidence_id == evidence_id).order_by(TextSegment.seq))]


@app.post("/api/cases/{case_id}/evidence/{evidence_id}/verify")
def verify_evidence(case_id: str, evidence_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    e = _evidence(s, user, case_id, evidence_id)
    ok = storage.verify(e.storage_key, e.sha256)
    audit.record("evidence.verified", actor=user.email, user_id=user.id, case_id=case_id, target_type="evidence",
                 target_id=e.id, details={"ok": ok, "sha256": e.sha256})
    return {"ok": ok, "sha256": e.sha256}


# ----------------------------------------------------------------- jobs
def job_dict(j: Job) -> dict:
    from sherlock.agents.orchestrator import overall_progress
    # SQLite hands datetimes back without a zone; they are stored in UTC, so say so.
    iso = lambda d: (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).isoformat() if d else None  # noqa: E731
    runs = list(j.agent_runs)
    return {"id": j.id, "status": j.status, "error": j.error,
            "progress": overall_progress(runs) if j.status == "running" else j.progress, "stage": j.stage,
            "created_at": iso(j.created_at), "started_at": iso(j.started_at),
            "finished_at": iso(j.finished_at), "heartbeat_at": iso(j.heartbeat_at),
            "server_time": datetime.now(timezone.utc).isoformat(),
            "capabilities": j.capabilities,
            "agents": [{"agent": r.agent, "status": r.status, "attempts": r.attempts, "error": r.error,
                        "summary": r.summary, "done": r.done_units or 0, "total": r.total_units or 0,
                        "detail": r.detail or "", "started_at": iso(r.started_at),
                        "finished_at": iso(r.finished_at), "updated_at": iso(r.updated_at or r.started_at)}
                       for r in runs]}


@app.post("/api/cases/{case_id}/analyze")
def analyze(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    case = require_case(s, user, case_id, "investigator")
    job = services.enqueue_analysis(s, case, user)
    s.commit()
    audit.record("job.queued", actor=user.email, user_id=user.id, case_id=case_id, target_type="job", target_id=job.id)
    return job_dict(job)


@app.get("/api/cases/{case_id}/jobs")
def list_jobs(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    return [job_dict(j) for j in s.scalars(select(Job).where(Job.case_id == case_id).order_by(Job.created_at.desc()).limit(20))]


@app.get("/api/cases/{case_id}/stream")
async def stream(case_id: str, request: Request, user: User = Depends(current_user)):
    """Server-Sent Events: pushes job status/progress whenever it changes."""
    def snapshot():
        with new_session() as s:
            require_case(s, user, case_id)
            j = s.scalars(select(Job).where(Job.case_id == case_id).order_by(Job.created_at.desc()).limit(1)).first()
            return job_dict(j) if j else None

    first = await run_in_threadpool(snapshot)  # raises 404 before streaming starts

    async def gen():
        last, data, started = None, first, time.time()
        while time.time() - started < 3600:
            if await request.is_disconnected():
                break
            payload = json.dumps(data, default=str)
            # server_time changes every tick; only push when the job itself changed
            key = json.dumps({k: v for k, v in data.items() if k != "server_time"}, default=str) if data else "null"
            if key != last:
                yield f"event: job\ndata: {payload}\n\n"
                last = key
            else:
                yield ": keepalive\n\n"
            await asyncio.sleep(1.0)
            data = await run_in_threadpool(snapshot)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ----------------------------------------------------------------- results
def _latest_job(s: Session, case_id: str) -> Job | None:
    return s.scalars(select(Job).where(Job.case_id == case_id, Job.status == "done")
                     .order_by(Job.finished_at.desc()).limit(1)).first()


def _cites(s: Session, case_id: str, cits: list[Citation]) -> list[dict]:
    evs = {}
    out = []
    for c in cits:
        ev = evs.get(c.evidence_id) or s.get(EvidenceItem, c.evidence_id)
        evs[c.evidence_id] = ev
        out.append({"evidence_id": c.evidence_id, "evidence_label": ev.label if ev else "?",
                    "filename": ev.original_filename if ev else "", "location": c.location,
                    "location_text": Location.describe(c.location or {}), "quote": c.quote, "agent": c.agent,
                    "confidence": c.confidence, "created_at": c.created_at.isoformat(),
                    "link": evidence_link(case_id, c.evidence_id, c.location or {})})
    return out


def finding_out(s: Session, case_id: str, f: Finding, cits: list[Citation]) -> dict:
    return {"id": f.id, "label": f.label, "agent": f.agent, "category": f.category, "claim": f.claim,
            "edited_claim": f.edited_claim, "rationale": f.rationale, "confidence": f.confidence,
            "factors": f.confidence_factors, "status": f.status, "critic_note": f.critic_note,
            "review_status": f.review_status, "review_note": f.review_note, "citations": _cites(s, case_id, cits)}


@app.get("/api/cases/{case_id}/findings")
def findings(case_id: str, status: str | None = None, category: str | None = None, agent: str | None = None,
             user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    job = _latest_job(s, case_id)
    if not job:
        return []
    q = select(Finding).where(Finding.job_id == job.id)
    if status:
        q = q.where(Finding.status == status)
    if category:
        q = q.where(Finding.category == category)
    if agent:
        q = q.where(Finding.agent == agent)
    fs = s.scalars(q.order_by(Finding.label)).all()
    cm = citations_for(s, "finding", [f.id for f in fs])
    return [finding_out(s, case_id, f, cm.get(f.id, [])) for f in fs]


class ReviewIn(BaseModel):
    action: Literal["approve", "reject", "edit", "reset"]
    note: str = Field(default="", max_length=4000)
    edited_claim: str = Field(default="", max_length=4000)


@app.post("/api/cases/{case_id}/findings/{finding_id}/review")
def review(case_id: str, finding_id: str, body: ReviewIn, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id, "reviewer")
    f = s.get(Finding, finding_id)
    if not f or f.case_id != case_id:
        raise HTTPException(404, "finding not found")
    if body.action in ("reject", "edit") and not body.note.strip():
        raise HTTPException(400, "a note explaining the decision is required for reject/edit")
    if body.action == "edit" and not body.edited_claim.strip():
        raise HTTPException(400, "edited_claim required")
    r = Review(case_id=case_id, fingerprint=f.fingerprint, finding_id=f.id, user_id=user.id, action=body.action,
               edited_claim=body.edited_claim.strip(), note=body.note.strip(), confidence_at_review=f.confidence)
    s.add(r)
    apply_review(f, r)
    s.commit()
    audit.record("finding.reviewed", actor=user.email, user_id=user.id, case_id=case_id, target_type="finding",
                 target_id=f.id, details={"action": body.action, "label": f.label, "note": body.note[:500],
                                          "edited_claim": body.edited_claim[:500], "original_claim": f.claim[:500]})
    return finding_out(s, case_id, f, citations_for(s, "finding", [f.id]).get(f.id, []))


@app.get("/api/cases/{case_id}/findings/{finding_id}/reviews")
def review_history(case_id: str, finding_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    f = s.get(Finding, finding_id)
    if not f or f.case_id != case_id:
        raise HTTPException(404, "finding not found")
    return [{"action": r.action, "note": r.note, "edited_claim": r.edited_claim, "at": r.created_at.isoformat(),
             "by": (s.get(User, r.user_id).email if s.get(User, r.user_id) else "?")}
            for r in s.scalars(select(Review).where(Review.fingerprint == f.fingerprint).order_by(Review.created_at))]


@app.get("/api/cases/{case_id}/timeline")
def get_timeline(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    job = _latest_job(s, case_id)
    if not job:
        return []
    evs = s.scalars(select(TimelineEvent).where(TimelineEvent.job_id == job.id)).all()
    cm = citations_for(s, "event", [e.id for e in evs])
    rows = [{"id": e.id, "ts": e.ts, "when_text": e.when_text, "precision": e.precision, "description": e.description,
             "origin": e.origin, "agent": e.agent, "confidence": e.confidence, "factors": e.confidence_factors,
             "group_id": e.group_id, "flags": e.flags, "citations": _cites(s, case_id, cm.get(e.id, []))}
            for e in evs]
    return sorted(rows, key=lambda r: (r["ts"] is None, r["ts"] or "", r["when_text"]))


@app.get("/api/cases/{case_id}/graph")
def graph(case_id: str, min_confidence: float = 0.0, include_cooccurrence: bool = True,
          user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    job = _latest_job(s, case_id)
    if not job:
        return {"nodes": [], "edges": []}
    ents = s.scalars(select(Entity).where(Entity.job_id == job.id)).all()
    em = citations_for(s, "entity", [e.id for e in ents])
    q = select(Relationship).where(Relationship.job_id == job.id, Relationship.confidence >= min_confidence)
    if not include_cooccurrence:
        q = q.where(Relationship.kind == "explicit")
    rels = s.scalars(q).all()
    rm = citations_for(s, "relationship", [r.id for r in rels])
    return {"nodes": [{"id": e.id, "name": e.name, "type": e.type, "aliases": e.aliases, "confidence": e.confidence,
                       "mentions": len(em.get(e.id, [])), "citations": _cites(s, case_id, em.get(e.id, [])[:20])}
                      for e in ents],
            "edges": [{"id": r.id, "source": r.src_id, "target": r.dst_id, "label": r.label, "kind": r.kind,
                       "agent": r.agent, "confidence": r.confidence, "factors": r.confidence_factors,
                       "weight": r.weight, "rationale": r.rationale,
                       "citations": _cites(s, case_id, rm.get(r.id, [])[:20])} for r in rels]}


@app.get("/api/cases/{case_id}/search")
def do_search(case_id: str, q: str = Query(min_length=1, max_length=500),
              mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
              user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    res = search.hybrid(s, case_id, q, mode)
    for r in res:
        r["link"] = evidence_link(case_id, r["evidence_id"], r["location"] or {})
        r["location_text"] = Location.describe(r["location"] or {})
    audit.record("case.searched", actor=user.email, user_id=user.id, case_id=case_id, details={"q": q[:200], "mode": mode})
    return {"embedder": search.get_embedder().name, "results": res}


# ----------------------------------------------------------------- reports
@app.post("/api/cases/{case_id}/reports")
def new_report(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    """Regenerate the report from current results (e.g. after human review)."""
    require_case(s, user, case_id, "reviewer")
    job = _latest_job(s, case_id)
    if not job:
        raise HTTPException(400, "run an analysis first")
    rep = build_report(s, case_id, job.id, created_by=user.id)
    s.commit()
    audit.record("report.generated", actor=user.email, user_id=user.id, case_id=case_id, target_type="report",
                 target_id=rep.id, details={"version": rep.version, "sha256": rep.content_sha256})
    return {"id": rep.id, "version": rep.version, "created_at": rep.created_at.isoformat()}


@app.get("/api/cases/{case_id}/reports")
def list_reports(case_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    require_case(s, user, case_id)
    return [{"id": r.id, "version": r.version, "created_at": r.created_at.isoformat(), "sha256": r.content_sha256,
             "by": r.created_by or "orchestrator"}
            for r in s.scalars(select(Report).where(Report.case_id == case_id).order_by(Report.version.desc()))]


def _report(s: Session, user: User, case_id: str, report_id: str) -> Report:
    require_case(s, user, case_id)
    r = s.get(Report, report_id)
    if not r or r.case_id != case_id:
        raise HTTPException(404, "report not found")
    return r


@app.get("/api/cases/{case_id}/reports/{report_id}")
def get_report(case_id: str, report_id: str, user: User = Depends(current_user), s: Session = Depends(db)):
    r = _report(s, user, case_id, report_id)
    audit.record("report.viewed", actor=user.email, user_id=user.id, case_id=case_id, target_type="report", target_id=r.id)
    return {"id": r.id, "version": r.version, "sha256": r.content_sha256, "content": r.content}


@app.get("/api/cases/{case_id}/reports/{report_id}/export")
def export_report(case_id: str, report_id: str, format: Literal["md", "html", "pdf", "docx", "json"] = "pdf",
                  user: User = Depends(current_user), s: Session = Depends(db)):
    r = _report(s, user, case_id, report_id)
    c = r.content
    body, mime = {
        "md": lambda: (exports.to_markdown(c).encode(), "text/markdown"),
        "html": lambda: (exports.to_html(c).encode(), "text/html"),
        "pdf": lambda: (exports.to_pdf(c), "application/pdf"),
        "docx": lambda: (exports.to_docx(c),
                         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        "json": lambda: (json.dumps(c, indent=2, default=str).encode(), "application/json"),
    }[format]()
    audit.record("report.exported", actor=user.email, user_id=user.id, case_id=case_id, target_type="report",
                 target_id=r.id, details={"format": format, "version": r.version})
    fname = f"sherlock-report-v{r.version}.{format}"
    return Response(body, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.get("/api/cases/{case_id}/audit")
def case_audit(case_id: str, limit: int = Query(200, le=2000), user: User = Depends(current_user),
               s: Session = Depends(db)):
    require_case(s, user, case_id)
    rows = s.scalars(select(AuditEntry).where(AuditEntry.case_id == case_id).order_by(AuditEntry.id.desc()).limit(limit))
    return [{"id": a.id, "ts": a.ts, "actor": a.actor, "action": a.action, "target_type": a.target_type,
             "target_id": a.target_id, "details": a.details, "hash": a.hash} for a in rows]


# ----------------------------------------------------------------- web UI
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
