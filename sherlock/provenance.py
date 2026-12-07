"""Source independence ("provenance groups").

Corroboration only means something when the agreeing sources are independent. Byte-identical
copies are obviously not, but neither are:

* near-identical text files (a statement and its revised version: shared wording >= 60%),
* near-identical images (resized / re-compressed copies: perceptual hash distance <= 10),
* an email and the attachments extracted from it (one communication from one sender).

`independence_keys()` maps every evidence id of a case to a group key; files with the same key
count as ONE source. Different archive members are not grouped: a ZIP is just a container.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

from sqlalchemy import select
from sqlalchemy.orm import Session

from sherlock.models import EvidenceItem, TextSegment

NEAR_DUP_TEXT = 0.6
NEAR_DUP_IMAGE = 10


def shingles(text: str, k: int = 5) -> set[str]:
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + k]) for i in range(max(0, len(toks) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class _UF:
    def __init__(self, keys):
        self.p = {k: k for k in keys}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def independence_keys(s: Session, case_id: str, job_id: str | None = None) -> dict[str, str]:
    evs = s.scalars(select(EvidenceItem).where(EvidenceItem.case_id == case_id)).all()
    uf = _UF([e.id for e in evs])
    by_sha = defaultdict(list)
    for e in evs:
        by_sha[e.sha256].append(e.id)
        parent = (e.meta or {}).get("parent_id")
        if parent and (e.meta or {}).get("derived_from") == "email_attachment" and parent in uf.p:
            uf.union(e.id, parent)
    for ids in by_sha.values():
        for x in ids[1:]:
            uf.union(ids[0], x)
    # near-duplicate text
    if job_id:
        texts = defaultdict(list)
        for seg in s.scalars(select(TextSegment).where(TextSegment.job_id == job_id,
                                                       TextSegment.source_kind.in_(("text", "record", "ocr", "asr")))):
            texts[seg.evidence_id].append(seg.text)
        sh = {k: shingles(" ".join(v)) for k, v in texts.items()}
        for a, b in combinations(sorted(sh), 2):
            if a in uf.p and b in uf.p and jaccard(sh[a], sh[b]) >= NEAR_DUP_TEXT:
                uf.union(a, b)
    # near-duplicate images (hashes are cached by the forensic agent in meta when available)
    from sherlock.agents.forensic import dhash
    from sherlock import storage
    imgs = []
    for e in evs:
        if e.kind != "image":
            continue
        h = (e.meta or {}).get("dhash")
        if h is None:
            try:
                h = dhash(storage.path_for_key(e.storage_key))
            except Exception:
                h = None
        if h is not None:
            imgs.append((e.id, int(h)))
    for (a, ha), (b, hb) in combinations(imgs, 2):
        if bin(ha ^ hb).count("1") <= NEAR_DUP_IMAGE:
            uf.union(a, b)
    return {e.id: uf.find(e.id) for e in evs}
