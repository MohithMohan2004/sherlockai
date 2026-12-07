"""Business operations shared by the HTTP API and the CLI."""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.orm import Session

from sherlock import audit, storage
from sherlock.config import get_settings
from sherlock.filetypes import is_allowed, kind_of
from sherlock.models import Case, CaseMember, EvidenceItem, Job, User

ROLE_RANK = {"viewer": 0, "reviewer": 1, "investigator": 2, "owner": 3}


class ServiceError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status, self.msg = status, msg


def case_role(s: Session, user: User, case_id: str) -> str | None:
    if user.role == "admin":
        return "owner"
    m = s.get(CaseMember, (case_id, user.id))
    return m.role if m else None


def require_case(s: Session, user: User, case_id: str, min_role: str = "viewer") -> Case:
    case = s.get(Case, case_id)
    role = case_role(s, user, case_id) if case else None
    if case is None or role is None:
        raise ServiceError(404, "case not found")  # do not reveal existence
    if ROLE_RANK[role] < ROLE_RANK[min_role]:
        raise ServiceError(403, f"requires {min_role} role on this case")
    return case


def create_case(s: Session, user: User, title: str, description: str = "", question: str = "") -> Case:
    if user.role == "reviewer":
        raise ServiceError(403, "reviewers cannot create cases")
    title = (title or "").strip()
    if not title:
        raise ServiceError(400, "title required")
    c = Case(title=title[:300], description=description[:5000], question=question[:2000], created_by=user.id)
    s.add(c)
    s.flush()
    s.add(CaseMember(case_id=c.id, user_id=user.id, role="owner"))
    s.flush()
    return c


def ingest(s: Session, case: Case, user: User, stream: BinaryIO, filename: str) -> EvidenceItem:
    """Store an upload immutably, hash it, sniff the type, scan it, catalogue it.
    Caller commits, then writes the audit entry."""
    settings = get_settings()
    display = storage.sanitize_filename(filename)
    try:
        obj = storage.store_stream(stream)
    except storage.UploadTooLarge as e:
        raise ServiceError(413, str(e))
    if not is_allowed(obj.mime, settings.allow_unknown_types, settings.expand_containers):
        raise ServiceError(415, f"file type {obj.mime} is not accepted")
    scan_status, scan_detail = storage.scan(storage.object_path(obj.sha256))
    # Lock the case row's counter to assign a stable, human-readable label.
    case = s.get(Case, case.id, with_for_update=True)
    case.evidence_counter = (case.evidence_counter or 0) + 1
    ev = EvidenceItem(case_id=case.id, label=f"EV-{case.evidence_counter:04d}", original_filename=display,
                      sha256=obj.sha256, size=obj.size, mime=obj.mime, declared_ext=Path(display).suffix.lower()[:20],
                      kind=kind_of(obj.mime), storage_key=obj.storage_key, scan_status=scan_status,
                      meta={"scan_detail": scan_detail, "deduplicated_blob": obj.already_existed},
                      uploaded_by=user.id)
    s.add(ev)
    s.flush()
    return ev


MAX_CHILDREN = 500                       # attachments / archive members per container
MAX_EXPANDED_BYTES = 2 * 1024 ** 3       # total uncompressed bytes per archive
MAX_RATIO = 200                          # compression ratio above this is treated as a zip bomb


def ingest_with_children(s: Session, case: Case, user: User, stream: BinaryIO, filename: str,
                         depth: int = 0) -> list[EvidenceItem]:
    """Ingest a file and, for containers, everything inside it: email attachments and ZIP members
    become evidence items of their own (hashed and stored the same way), linked to the parent by
    `meta.parent_id`, so each can be analysed, cited and verified on its own. The container itself
    stays in the case untouched, as the original. Unsafe members (path tricks, zip bombs, nested
    containers beyond two levels, executables) are skipped and listed on the parent."""
    parent = ingest(s, case, user, stream, filename)
    items = [parent]
    if depth >= 2 or not get_settings().expand_containers:
        return items
    try:
        if parent.kind == "email":
            children, skipped = _email_children(parent)
            how = "email_attachment"
        elif parent.mime == "application/zip":
            children, skipped = _zip_children(parent)
            how = "archive_member"
        else:
            return items
    except Exception as e:  # a malformed container is still kept as evidence
        meta = dict(parent.meta or {})
        meta["expansion_error"] = f"{type(e).__name__}: {e}"[:300]
        parent.meta = meta
        return items
    extracted = []
    for name, member_path, data in children:
        import io
        try:
            kids = ingest_with_children(s, case, user, io.BytesIO(data), name, depth + 1)
        except ServiceError as e:
            skipped.append({"name": member_path, "reason": e.msg})
            continue
        child = kids[0]
        m = dict(child.meta or {})
        m.update(parent_id=parent.id, parent_label=parent.label, derived_from=how, member_path=member_path[:300])
        child.meta = m
        extracted.append({"label": child.label, "name": member_path[:300], "id": child.id})
        items += kids
    meta = dict(parent.meta or {})
    meta.update(children=extracted, skipped_children=skipped[:100])
    parent.meta = meta
    s.flush()
    return items


def _email_children(ev: EvidenceItem) -> tuple[list[tuple[str, str, bytes]], list[dict]]:
    import email
    import email.policy
    msg = email.message_from_bytes(storage.path_for_key(ev.storage_key).read_bytes(), policy=email.policy.default)
    out, skipped = [], []
    for i, part in enumerate(msg.iter_attachments()):
        name = part.get_filename() or f"attachment_{i + 1}"
        try:
            data = part.get_content()
        except Exception as e:
            skipped.append({"name": name, "reason": f"undecodable ({type(e).__name__})"})
            continue
        if isinstance(data, str):
            data = data.encode(part.get_content_charset() or "utf-8", errors="replace")
        elif hasattr(data, "as_bytes"):  # attached message/rfc822
            data = data.as_bytes()
        if len(out) >= MAX_CHILDREN:
            skipped.append({"name": name, "reason": "too many attachments"})
            continue
        out.append((name, name, bytes(data)))
    return out, skipped


def _zip_children(ev: EvidenceItem) -> tuple[list[tuple[str, str, bytes]], list[dict]]:
    import zipfile
    path = storage.path_for_key(ev.storage_key)
    out, skipped, total = [], [], 0
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir():
                continue
            base = storage.sanitize_filename(name)
            if name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/") or base.startswith("."):
                skipped.append({"name": name[:300], "reason": "unsafe or hidden path"})
                continue
            if info.flag_bits & 0x1:
                skipped.append({"name": name[:300], "reason": "encrypted member"})
                continue
            if info.compress_size and info.file_size / max(info.compress_size, 1) > MAX_RATIO:
                skipped.append({"name": name[:300], "reason": "suspicious compression ratio (possible zip bomb)"})
                continue
            if len(out) >= MAX_CHILDREN or total + info.file_size > MAX_EXPANDED_BYTES:
                skipped.append({"name": name[:300], "reason": "archive expansion limit reached"})
                continue
            with z.open(info) as fh:
                data = fh.read(info.file_size + 1)
            if len(data) > info.file_size:  # header lied about the size
                skipped.append({"name": name[:300], "reason": "member larger than declared"})
                continue
            total += len(data)
            out.append((base, name, data))
    return out, skipped


def enqueue_analysis(s: Session, case: Case, user: User) -> Job:
    active = s.scalars(select(Job).where(Job.case_id == case.id, Job.status.in_(("queued", "running")))).first()
    if active:
        raise ServiceError(409, "an analysis job is already queued or running for this case")
    if not s.scalars(select(EvidenceItem.id).where(EvidenceItem.case_id == case.id)).first():
        raise ServiceError(400, "upload evidence first")
    job = Job(case_id=case.id, created_by=user.id)
    s.add(job)
    s.flush()
    return job


def audit_upload(user: User, ev: EvidenceItem) -> None:
    parent = (ev.meta or {}).get("parent_label")
    audit.record("evidence.extracted" if parent else "evidence.uploaded", actor=user.email, user_id=user.id,
                 case_id=ev.case_id, target_type="evidence", target_id=ev.id,
                 details={"label": ev.label, "filename": ev.original_filename, "sha256": ev.sha256,
                          "size": ev.size, "mime": ev.mime, "scan": ev.scan_status,
                          **({"parent": parent, "derived_from": ev.meta.get("derived_from"),
                              "member_path": ev.meta.get("member_path")} if parent else {})})
