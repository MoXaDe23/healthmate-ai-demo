"""Backward-compatible facade re-exporting HealthMate AI's v2 clinical triage engine."""

from healthmate.triage import (
    KEYWORDS,
    RiskFactor,
    TriageResult,
    build_sbar_summary,
    detect_flags,
    evaluate_risk_factors,
    risk_score,
    triage,
)

__all__ = [
    "KEYWORDS",
    "RiskFactor",
    "TriageResult",
    "build_sbar_summary",
    "detect_flags",
    "evaluate_risk_factors",
    "risk_score",
    "triage",
]
