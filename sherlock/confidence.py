"""Explainable confidence scoring.

score = clamp(base_prior x product(factor multipliers), 0.01, 0.99)

* `base_prior` depends on HOW the observation was made (hash comparison, reading a
  metadata field, grounded LLM extraction, rule-based extraction, vision model...).
* Each factor records a named reason that raised or lowered the score.

These priors are engineering estimates, not statistically calibrated
probabilities. Every human approve/reject decision is stored together with the
confidence the finding had at review time; `calibration_report()` compares
predicted confidence with the observed approval rate per bucket so the priors
can be re-tuned with real data (see /api/calibration).
"""
from __future__ import annotations

import re

from sherlock.schemas import Factor

# Priors by observation method
BASE = {
    "hash": 0.99,              # cryptographic comparison
    "metadata": 0.9,           # field read directly from file bytes (the VALUE may still be forged)
    "llm_grounded": 0.75,      # LLM extraction whose quote was found verbatim in the source
    "rule": 0.55,              # regex / heuristic extraction
    "vision": 0.6,             # vision-language model observation
    "heuristic_forensic": 0.7, # metadata-anomaly heuristics
    "co_occurrence": 0.4,      # two entities appear together (not proof of a relationship)
}

HEDGES = re.compile(
    r"\b(maybe|perhaps|possibly|probably|might|may have|i think|i believe|i guess|"
    r"approximately|around|about|roughly|allegedly|reportedly|apparently|seems?|"
    r"not sure|unclear|can't remember|cannot recall|i don't recall)\b", re.I)
REPORTED = re.compile(r"\b(said|told|claimed|stated|according to|reported|heard)\b", re.I)


def combine(base: float, factors: list[Factor]) -> float:
    score = base
    for f in factors:
        score *= f.multiplier
    return round(max(0.01, min(0.99, score)), 3)


def f(name: str, multiplier: float, reason: str) -> Factor:
    return Factor(name=name, multiplier=multiplier, reason=reason)


def language_factors(text: str, reported: bool = True) -> list[Factor]:
    """reported=False when the claim IS the verbatim sentence (attribution included)."""
    out = []
    if HEDGES.search(text or ""):
        out.append(f("hedged_language", 0.8, "source wording is hedged or approximate"))
    if reported and REPORTED.search(text or ""):
        out.append(f("reported_speech", 0.9, "second-hand / reported statement"))
    return out


def explain(base: float, factors: list[dict] | list[Factor]) -> str:
    parts = [f"base {base:.2f}"]
    for x in factors:
        d = x if isinstance(x, dict) else x.model_dump()
        sign = "+" if d["multiplier"] >= 1 else "-"
        parts.append(f"{sign} {d['name']} (x{d['multiplier']:.2f}: {d['reason']})")
    return "; ".join(parts)


def calibration_report(pairs: list[tuple[float, bool]], buckets: int = 5) -> list[dict]:
    """pairs = [(confidence_at_review, approved?)] -> reliability table."""
    rows = []
    for i in range(buckets):
        lo, hi = i / buckets, (i + 1) / buckets
        sel = [ok for c, ok in pairs if lo <= c < hi or (i == buckets - 1 and c == 1.0)]
        rows.append({
            "bucket": f"{lo:.1f}-{hi:.1f}", "n": len(sel),
            "mean_predicted": round((lo + hi) / 2, 2),
            "observed_approval_rate": round(sum(sel) / len(sel), 3) if sel else None,
        })
    return rows
