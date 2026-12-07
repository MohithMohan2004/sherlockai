"""HTTP API tests: auth, access control, uploads, jobs, review workflow, reports, search, audit."""
import io

import pytest
from fastapi.testclient import TestClient

from sherlock import jobs
from sherlock.api.app import app

CSRF = {"X-Sherlock-CSRF": "1"}
PW = "correct horse battery"


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def register_admin(c):
    r = c.post("/api/auth/register", json={"email": "admin@x.io", "password": PW, "name": "Admin"})
    assert r.status_code == 200 and r.json()["role"] == "admin"
    return r


def make_case(c, title="Case A"):
    r = c.post("/api/cases", json={"title": title, "question": "What happened?"}, headers=CSRF)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def upload(c, cid, files):
    r = c.post(f"/api/cases/{cid}/evidence", files=[("files", f) for f in files], headers=CSRF)
    assert r.status_code == 200, r.text
    return r.json()["results"]


def test_auth_flow_and_registration_lock(client):
    assert client.get("/api/auth/status").json()["needs_setup"] is True
    register_admin(client)
    assert client.get("/api/auth/me").json()["email"] == "admin@x.io"
    # second self-registration is closed
    c2 = TestClient(app)
    assert c2.post("/api/auth/register", json={"email": "b@x.io", "password": PW}).status_code == 403
    # weak password / bad login / throttling
    assert client.post("/api/users", json={"email": "c@x.io", "password": "short"}, headers=CSRF).status_code == 400
    for _ in range(5):
        assert c2.post("/api/auth/login", json={"email": "admin@x.io", "password": "wrong-password"}).status_code == 401
    assert c2.post("/api/auth/login", json={"email": "admin@x.io", "password": PW}).status_code == 429


def test_csrf_header_required_for_cookie_writes(client):
    register_admin(client)
    assert client.post("/api/cases", json={"title": "x"}).status_code == 403
    assert client.post("/api/cases", json={"title": "x"}, headers=CSRF).status_code == 200


def test_case_isolation_between_users(client):
    register_admin(client)
    cid = make_case(client)
    client.post("/api/users", json={"email": "inv@x.io", "password": PW, "role": "investigator"}, headers=CSRF)
    other = TestClient(app)
    other.post("/api/auth/login", json={"email": "inv@x.io", "password": PW})
    assert other.get(f"/api/cases/{cid}").status_code == 404
    assert other.get("/api/cases").json() == []
    # grant reviewer: can read and review, cannot upload
    client.post(f"/api/cases/{cid}/members", json={"email": "inv@x.io", "role": "reviewer"}, headers=CSRF)
    assert other.get(f"/api/cases/{cid}").status_code == 200
    r = other.post(f"/api/cases/{cid}/evidence", files=[("files", ("a.txt", b"hello"))], headers=CSRF)
    assert r.status_code == 403


def test_upload_validation_and_safe_serving(client):
    register_admin(client)
    cid = make_case(client)
    res = upload(client, cid, [("../../etc/passwd", b"root:x:0:0"), ("tool.exe", b"MZ\x90\x00binary"),
                               ("page.html", b"<html><script>alert(1)</script></html>"),
                               ("dup.txt", b"root:x:0:0")])
    assert res[0]["ok"] and res[0]["evidence"]["filename"] == "passwd"
    assert not res[1]["ok"] and "not accepted" in res[1]["error"]
    assert res[2]["ok"] and res[3]["ok"]
    assert res[0]["evidence"]["sha256"] == res[3]["evidence"]["sha256"]
    labels = [r["evidence"]["label"] for r in res if r["ok"]]
    assert labels == ["EV-0001", "EV-0002", "EV-0003"]
    html_id = res[2]["evidence"]["id"]
    r = client.get(f"/api/cases/{cid}/evidence/{html_id}/content")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")  # never rendered as HTML
    assert "sandbox" in r.headers["content-security-policy"] and r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-evidence-sha256"] == res[2]["evidence"]["sha256"]


def test_full_workflow(client, sample_case):
    register_admin(client)
    cid = make_case(client)
    files = [(p.name, p.read_bytes()) for p in sorted(sample_case.iterdir())]
    res = upload(client, cid, files)
    assert all(r["ok"] for r in res) and len(res) == 6
    r = client.post(f"/api/cases/{cid}/analyze", headers=CSRF)
    assert r.status_code == 200 and r.json()["status"] == "queued"
    assert client.post(f"/api/cases/{cid}/analyze", headers=CSRF).status_code == 409  # one job at a time
    assert jobs.run_once() is True
    job = client.get(f"/api/cases/{cid}/jobs").json()[0]
    assert job["status"] == "done" and job["progress"] == 1.0
    assert {a["agent"] for a in job["agents"]} >= {"evidence", "document", "media", "forensic", "timeline",
                                                    "relationship", "critic", "report"}

    fs = client.get(f"/api/cases/{cid}/findings").json()
    assert fs and all(f["citations"] for f in fs)
    stmt = next(f for f in fs if f["category"] == "statement" and f["status"] == "supported")
    # review workflow
    url = f"/api/cases/{cid}/findings/{stmt['id']}/review"
    assert client.post(url, json={"action": "reject"}, headers=CSRF).status_code == 400  # note required
    r = client.post(url, json={"action": "edit", "note": "clarify wording", "edited_claim": "Edited by reviewer."}, headers=CSRF)
    assert r.json()["review_status"] == "edited"
    hist = client.get(f"/api/cases/{cid}/findings/{stmt['id']}/reviews").json()
    assert hist[-1]["action"] == "edit" and hist[-1]["by"] == "admin@x.io"

    # reports: regenerate applies the review, exports keep links
    rep = client.post(f"/api/cases/{cid}/reports", headers=CSRF).json()
    assert rep["version"] == 2
    content = client.get(f"/api/cases/{cid}/reports/{rep['id']}").json()["content"]
    edited = [f for f in content["key_findings"] if f["claim"] == "Edited by reviewer."]
    assert edited and edited[0]["original_claim"] == stmt["claim"]
    for fmt, magic in (("pdf", b"%PDF"), ("docx", b"PK"), ("md", b"# Investigation Report"), ("html", b"<!doctype html>")):
        r = client.get(f"/api/cases/{cid}/reports/{rep['id']}/export?format={fmt}")
        assert r.status_code == 200 and r.content.startswith(magic), fmt
        if fmt in ("md", "html"):
            assert b"#/case/" + cid.encode() + b"/evidence/" in r.content
    docx = client.get(f"/api/cases/{cid}/reports/{rep['id']}/export?format=docx").content
    import zipfile
    rels = zipfile.ZipFile(io.BytesIO(docx)).read("word/_rels/document.xml.rels").decode()
    assert "/#/case/" in rels and 'TargetMode="External"' in rels

    # timeline / graph / search
    tl = client.get(f"/api/cases/{cid}/timeline").json()
    assert any(any(x.startswith("conflict:") for x in e["flags"]) for e in tl)
    g = client.get(f"/api/cases/{cid}/graph").json()
    assert g["nodes"] and g["edges"] and all(e["citations"] for e in g["edges"])
    sr = client.get(f"/api/cases/{cid}/search", params={"q": "laptops missing"}).json()
    assert sr["results"] and "laptops" in sr["results"][0]["text"]
    assert client.get(f"/api/cases/{cid}/search", params={"q": 'x" OR 1=1 NEAR(('}).status_code == 200  # no FTS injection

    # audit trail: every step recorded, chain intact
    actions = {a["action"] for a in client.get(f"/api/cases/{cid}/audit?limit=2000").json()}
    assert {"case.created", "evidence.uploaded", "job.queued", "job.started", "agent.completed", "finding.reviewed",
            "report.generated", "report.exported", "case.searched"} <= actions
    assert client.get("/api/audit/verify").json()["ok"] is True
    cal = client.get("/api/calibration").json()
    assert cal["n_reviews"] == 1
