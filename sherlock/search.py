"""Hybrid search over extracted evidence text: keyword (SQLite FTS5 / BM25) +
vector similarity, merged with reciprocal-rank fusion.

Embeddings:
* "hashing" (default, no downloads): signed feature hashing of word uni/bi-grams.
  This is LEXICAL similarity, not true semantic search. It is honest about that.
* "fastembed" (optional `pip install fastembed`): BAAI/bge-small-en-v1.5 sentence
  embeddings, i.e. real semantic search, computed locally.
Vectors are stored per text segment; search is brute-force cosine in numpy, which is
fine up to a few hundred thousand segments per case. Swap for pgvector/Qdrant beyond that.
"""
from __future__ import annotations

import hashlib
import logging
import re

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from sherlock.config import get_settings
from sherlock.models import EvidenceItem, TextSegment

log = logging.getLogger("sherlock.search")
DIM = 512
_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    name = "hashing"
    dim = DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = _TOKEN.findall(t.lower())
            grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for g in grams:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
                out[i, h % DIM] += 1.0 if (h >> 63) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class OllamaEmbedder:
    """Local embedding model served by Ollama (e.g. bge-m3, qwen3-embedding). Real semantic search."""
    name = "ollama"

    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model
        self.dim = len(self._call(["probe"])[0])
        self.name = f"ollama:{model}"

    def _call(self, texts: list[str]) -> list[list[float]]:
        import json
        import urllib.request
        req = urllib.request.Request(self.url + "/api/embed", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": self.model, "input": texts}).encode())
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["embeddings"]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 32):
            out += self._call([t[:4000] for t in texts[i:i + 32]])
        v = np.array(out, dtype=np.float32).reshape(len(texts), self.dim)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class FastEmbedder:
    name = "fastembed"

    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
        self.dim = 384

    def embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        s = get_settings()
        if s.embeddings == "ollama":
            try:
                _embedder = OllamaEmbedder(s.ollama_url, s.ollama_embed_model)
            except Exception as e:
                log.warning("Ollama embeddings unavailable (%s); falling back to hashing embeddings", e)
                _embedder = HashingEmbedder()
        elif s.embeddings == "fastembed":
            try:
                _embedder = FastEmbedder()
            except Exception as e:
                log.warning("fastembed unavailable (%s); falling back to hashing embeddings", e)
                _embedder = HashingEmbedder()
        else:
            _embedder = HashingEmbedder()
    return _embedder


def embed_segments(segs: list[TextSegment]) -> None:
    """Fill in missing embeddings. This can be slow (a model call per batch), so callers run it
    before their first write: SQLite has one writer, and every other agent waits (up to
    busy_timeout, then fails with "database is locked") while a write transaction is open."""
    todo = [x for x in segs if x.embedding is None]
    if not todo:
        return
    vecs = get_embedder().embed([x.text for x in todo])
    for seg, v in zip(todo, vecs):
        seg.embedding = v.astype(np.float32).tobytes()


def index_segments(s: Session, segs: list[TextSegment]) -> None:
    if not segs:
        return
    embed_segments(segs)  # no-op when the caller already embedded them outside the transaction
    s.flush()
    if s.bind.dialect.name == "sqlite":
        s.execute(text("INSERT INTO segment_fts(text, segment_id, case_id) VALUES (:t, :i, :c)"),
                  [{"t": x.text, "i": x.id, "c": x.case_id} for x in segs])


def clear_index(s: Session, case_id: str) -> None:
    if s.bind.dialect.name == "sqlite":
        s.execute(text("DELETE FROM segment_fts WHERE case_id = :c"), {"c": case_id})


def _fts_query(q: str) -> str:
    # Quote every token: user input can never inject FTS5 syntax.
    toks = re.findall(r"\w+", q, re.UNICODE)
    return " OR ".join(f'"{t}"' for t in toks[:30])


def keyword(s: Session, case_id: str, q: str, limit: int = 30) -> list[tuple[int, float]]:
    fq = _fts_query(q)
    if not fq:
        return []
    rows = s.execute(text("SELECT segment_id, bm25(segment_fts) AS score FROM segment_fts "
                          "WHERE segment_fts MATCH :q AND case_id = :c ORDER BY score LIMIT :n"),
                     {"q": fq, "c": case_id, "n": limit}).all()
    return [(int(r[0]), float(-r[1])) for r in rows]


def semantic(s: Session, case_id: str, q: str, limit: int = 30) -> list[tuple[int, float]]:
    emb = get_embedder()
    rows = s.execute(select(TextSegment.id, TextSegment.embedding)
                     .where(TextSegment.case_id == case_id, TextSegment.embedding.is_not(None))).all()
    if not rows:
        return []
    ids = [r[0] for r in rows]
    mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    if mat.shape[1] != getattr(emb, "dim", DIM):
        return []  # index built with another embedder; re-run analysis to rebuild
    qv = emb.embed([q])[0]
    scores = mat @ qv
    order = np.argsort(-scores)[:limit]
    return [(ids[i], float(scores[i])) for i in order if scores[i] > 0.05]


def hybrid(s: Session, case_id: str, q: str, mode: str = "hybrid", limit: int = 20) -> list[dict]:
    kw = keyword(s, case_id, q) if mode in ("hybrid", "keyword") else []
    sem = semantic(s, case_id, q) if mode in ("hybrid", "semantic") else []
    fused: dict[int, float] = {}
    for lst in (kw, sem):
        for rank, (sid, _) in enumerate(lst):
            fused[sid] = fused.get(sid, 0.0) + 1.0 / (60 + rank)
    kw_ids, sem_ids = {i for i, _ in kw}, {i for i, _ in sem}
    top = sorted(fused.items(), key=lambda x: -x[1])[:limit]
    out = []
    for sid, score in top:
        seg = s.get(TextSegment, sid)
        ev = s.get(EvidenceItem, seg.evidence_id) if seg else None
        if not seg or not ev:
            continue
        out.append({"segment_id": sid, "score": round(score, 5), "text": seg.text[:600],
                    "source_kind": seg.source_kind, "location": seg.location,
                    "evidence_id": ev.id, "evidence_label": ev.label, "filename": ev.original_filename,
                    "matched_by": [m for m, ids in (("keyword", kw_ids), ("semantic", sem_ids)) if sid in ids]})
    return out
