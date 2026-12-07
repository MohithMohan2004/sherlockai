"""Standard agent input/output contract.

Every agent returns an `AgentOutput`. Every finding / entity / relation / event in it
carries at least one `SourceRef` (evidence id + exact location + optional verbatim
quote), the producing agent's name, a 0-1 confidence and the factors that explain
that confidence. Items without a source never reach the report as fact: the critic
labels them "unverified".
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

EntityType = Literal["person", "organization", "place", "object", "device", "vehicle", "other"]


class Location(BaseModel):
    """Where inside a piece of evidence something was observed. All fields optional;
    agents fill what applies to the media type."""
    page: Optional[int] = None                 # 1-based PDF page
    char_start: Optional[int] = None           # offsets into the segment's text
    char_end: Optional[int] = None
    segment_seq: Optional[int] = None          # which extracted text segment
    paragraph: Optional[int] = None            # DOCX paragraph index
    timestamp_s: Optional[float] = None        # video/audio offset in seconds
    end_s: Optional[float] = None
    frame: Optional[int] = None
    bbox: Optional[list[float]] = None         # [x, y, w, h] normalised 0..1
    field: Optional[str] = None                # metadata field, e.g. "exif.DateTimeOriginal"
    record: Optional[str] = None               # structured-data record, e.g. "row 4 (line 6)", "readings[2]"

    def compact(self) -> dict:
        return self.model_dump(exclude_none=True)

    @staticmethod
    def describe(loc: dict) -> str:
        parts = []
        if loc.get("page") is not None:
            parts.append(f"p.{loc['page']}")
        if loc.get("paragraph") is not None:
            parts.append(f"para {loc['paragraph']}")
        if loc.get("timestamp_s") is not None:
            t = float(loc["timestamp_s"])
            parts.append(f"@{int(t // 60):02d}:{t % 60:05.2f}")
        if loc.get("frame") is not None:
            parts.append(f"frame {loc['frame']}")
        if loc.get("bbox"):
            parts.append("region " + ",".join(f"{v:.2f}" for v in loc["bbox"]))
        if loc.get("char_start") is not None:
            parts.append(f"chars {loc['char_start']}-{loc.get('char_end')}")
        if loc.get("record"):
            parts.append(str(loc["record"]))
        if loc.get("field"):
            parts.append(f"field {loc['field']}")
        return ", ".join(parts) or "whole item"


class SourceRef(BaseModel):
    evidence_id: str
    location: Location = Field(default_factory=Location)
    quote: str = ""                            # verbatim text from the source, if textual


class Factor(BaseModel):
    """One explainable contribution to a confidence score."""
    name: str
    multiplier: float                          # applied to the running score
    reason: str


class AgentFinding(BaseModel):
    category: str                              # claim|metadata|integrity|authenticity|duplicate|
                                               # visual|timeline_conflict|security|...
    claim: str
    sources: list[SourceRef]
    base: float                                # prior for the extraction method
    factors: list[Factor] = Field(default_factory=list)
    rationale: str = ""


class AgentEntity(BaseModel):
    name: str
    type: EntityType = "other"
    sources: list[SourceRef]
    base: float = 0.6
    factors: list[Factor] = Field(default_factory=list)


class AgentRelation(BaseModel):
    src: str
    src_type: EntityType = "other"
    dst: str
    dst_type: EntityType = "other"
    label: str
    kind: Literal["explicit", "co-occurrence"] = "explicit"
    sources: list[SourceRef]
    base: float = 0.6
    factors: list[Factor] = Field(default_factory=list)
    rationale: str = ""


class AgentEvent(BaseModel):
    when_text: str
    ts: Optional[str] = None                   # normalised ISO-8601
    precision: str = "unknown"
    description: str
    origin: Literal["content", "metadata"] = "content"
    sources: list[SourceRef]
    base: float = 0.6
    factors: list[Factor] = Field(default_factory=list)


class Segment(BaseModel):
    evidence_id: str
    seq: int
    text: str
    source_kind: Literal["text", "ocr", "asr", "metadata", "vision", "record", "revision"] = "text"
    location: Location = Field(default_factory=Location)


class AgentOutput(BaseModel):
    agent: str
    findings: list[AgentFinding] = Field(default_factory=list)
    entities: list[AgentEntity] = Field(default_factory=list)
    relations: list[AgentRelation] = Field(default_factory=list)
    events: list[AgentEvent] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    metrics: dict = Field(default_factory=dict)
