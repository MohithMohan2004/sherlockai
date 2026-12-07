"""Find and normalise dates/times in text and metadata fields."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], start=1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9
MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
TIME = r"(?P<h>[01]?\d|2[0-3])[:.](?P<mi>[0-5]\d)(?::(?P<s>[0-5]\d))?\s*(?P<ampm>[ap]\.?m\.?)?"


@dataclass
class DateHit:
    start: int
    end: int
    text: str
    iso: str | None
    precision: str
    flags: list[str] = field(default_factory=list)


def _mk(y, mo, d, h=None, mi=None, s=None, ampm=None):
    y, mo, d = int(y), int(mo), int(d)
    if ampm and h is not None:
        h = int(h) % 12 + (12 if ampm.lower().startswith("p") else 0)
    try:
        if h is None:
            datetime(y, mo, d)
            return f"{y:04d}-{mo:02d}-{d:02d}", "day"
        dt = datetime(y, mo, d, int(h), int(mi), int(s or 0))
        return dt.isoformat(), "second" if s else "minute"
    except ValueError:
        return None, "unknown"


PATTERNS = [
    # 2026-03-01T02:10:00 / 2026-03-01 02:10
    ("iso_dt", re.compile(r"\b(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})[T ]" + TIME, re.I)),
    # 02:10 on 2026-03-01
    ("time_on_iso", re.compile(TIME + r"\s+on\s+(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})\b", re.I)),
    # 2026-03-01 at 02:10
    ("iso_at_time", re.compile(r"\b(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})\s+at\s+" + TIME, re.I)),
    ("iso", re.compile(r"\b(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})\b")),
    # March 1, 2026 / Mar 1 2026
    ("mdy_name", re.compile(r"\b(?P<mon>" + MON + r")\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y>\d{4})\b", re.I)),
    # 1 March 2026
    ("dmy_name", re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?P<mon>" + MON + r")\.?,?\s+(?P<y>\d{4})\b", re.I)),
    # 01/03/2026 (ambiguous) - interpreted day-first, flagged
    ("numeric", re.compile(r"\b(?P<a>\d{1,2})[/.](?P<b>\d{1,2})[/.](?P<y>\d{4})\b")),
]


def find_dates(text: str) -> list[DateHit]:
    hits: list[DateHit] = []
    taken: list[tuple[int, int]] = []
    for name, rx in PATTERNS:
        for m in rx.finditer(text):
            if any(m.start() < e and m.end() > s for s, e in taken):
                continue
            g = m.groupdict()
            flags = []
            if name in ("mdy_name", "dmy_name"):
                mon = g["mon"].lower().rstrip(".")
                iso, prec = _mk(g["y"], MONTHS.get(mon) or MONTHS[mon[:3]], g["d"])
            elif name == "numeric":
                a, b = int(g["a"]), int(g["b"])
                if a <= 12 and b <= 12 and a != b:
                    flags.append("ambiguous_day_month")
                day, mon = (a, b) if a > 12 or b <= 12 else (b, a)
                iso, prec = _mk(g["y"], mon, day)
            else:
                iso, prec = _mk(g["y"], g["mo"], g["d"], g.get("h"), g.get("mi"), g.get("s"), g.get("ampm"))
            if iso is None:
                flags.append("invalid_date")
            hits.append(DateHit(m.start(), m.end(), m.group(0), iso, prec, flags))
            taken.append((m.start(), m.end()))
    return sorted(hits, key=lambda h: h.start)


def parse_metadata_date(value: str) -> tuple[str | None, str]:
    """EXIF '2026:03:01 02:10:00', PDF 'D:20260301021000Z', ISO strings."""
    if not value:
        return None, "unknown"
    v = str(value).strip()
    m = re.match(r"^D?:?(\d{4})(\d{2})(\d{2})(\d{2})?(\d{2})?(\d{2})?", v)
    if m and not re.match(r"^\d{4}[-:]", v):
        y, mo, d, h, mi, s = m.groups()
        return _mk(y, mo, d, h, mi or ("0" if h else None), s)
    m = re.match(r"^(\d{4})[:-](\d{2})[:-](\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?", v)
    if m:
        y, mo, d, h, mi, s = m.groups()
        return _mk(y, mo, d, h, mi, s)
    hits = find_dates(v)
    return (hits[0].iso, hits[0].precision) if hits else (None, "unknown")


def normalise_free(when: str) -> tuple[str | None, str]:
    """Normalise a model-provided 'when' string."""
    if not when or when.strip().lower() in {"unknown", "n/a", "none"}:
        return None, "unknown"
    hits = find_dates(when)
    if hits and hits[0].iso:
        return hits[0].iso, hits[0].precision
    return parse_metadata_date(when)


# Bare clock times ("at 22:30", "11 pm"). A colon is required for 24h times so that decimals
# such as "17.9 kg" or "18.20" are not read as times; "11 pm" style needs the am/pm marker.
BARE_TIME = re.compile(
    r"(?<![\d:.\-/T])(?:(?P<h>[01]?\d|2[0-3]):(?P<mi>[0-5]\d)(?::(?P<s>[0-5]\d))?(?:\s*(?P<ampm>[ap]\.?m\b\.?))?"
    r"|(?P<h2>1[0-2]|0?[1-9])\s*(?P<ampm2>[ap]\.?m\b\.?))(?![\d:])", re.I)
CONTEXT_DATE_PRECISIONS = ("day", "minute", "second")


@dataclass
class TimeHit:
    start: int
    end: int
    text: str
    hhmm: str          # "HH:MM:SS"
    precision: str


def find_times(text: str, exclude: list[tuple[int, int]] | None = None) -> list[TimeHit]:
    """Clock times that are NOT part of a full date expression (pass the date hits' spans)."""
    exclude = exclude or []
    out = []
    for m in BARE_TIME.finditer(text):
        if any(m.start() < e and m.end() > s for s, e in exclude):
            continue
        g = m.groupdict()
        if g["h"] is not None:
            h, mi, s = int(g["h"]), int(g["mi"]), int(g["s"] or 0)
            ampm = g["ampm"]
        else:
            h, mi, s, ampm = int(g["h2"]), 0, 0, g["ampm2"]
        if ampm:
            if h > 12:
                continue
            h = h % 12 + (12 if ampm.lower().startswith("p") else 0)
        out.append(TimeHit(m.start(), m.end(), m.group(0).strip(), f"{h:02d}:{mi:02d}:{s:02d}",
                           "second" if g.get("s") else "minute"))
    return out


def anchor(day_iso: str, t: TimeHit) -> str:
    return f"{day_iso[:10]}T{t.hhmm}"
