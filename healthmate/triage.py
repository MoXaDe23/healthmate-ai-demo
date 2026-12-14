"""Safety-first clinical triage engine inspired by WHO IMCI & emergency red-flag protocols.

Key guarantees:
- ANY single red flag (difficulty breathing, chest pain, confusion, fainting/seizure,
  unusual bleeding, stroke signs, meningitis signs, obstetric danger, severe pediatric
  danger, or hyperpyrexia >= 40°C) triggers IMMEDIATE URGENT escalation.
- Negation-aware multilingual NLP feeds both triage flags and ML features.
- Cross-checks calibrated ML condition urgency floors so high-acuity predictions never
  silently contradict triage advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from healthmate.i18n import get_advice, get_disclaimers, get_text
from healthmate.knowledge_base import (
    Facility,
    get_condition_info,
    recommend_facilities,
)
from healthmate.nlp import ExtractionResult, TRIAGE_KEYWORDS, extract_clinical_signals

# Exported for backward compatibility
KEYWORDS = TRIAGE_KEYWORDS


@dataclass
class RiskFactor:
    code: str
    reason: str
    points: int
    category: str  # "RED_FLAG" | "MODERATE" | "VULNERABILITY" | "ML_SAFETY"
    is_red_flag: bool = False


@dataclass
class TriageResult:
    level: str  # "SELF_CARE" | "CLINIC" | "URGENT"
    title: str
    reasons: List[str]
    advice: List[str]
    disclaimers: List[str]
    suggested_facilities: List[str]
    # Extended v2 fields (with defaults for backward compatibility)
    acuity_score: int = 0  # 0-100 clinical acuity index
    raw_score: int = 0
    red_flag_triggered: bool = False
    ml_escalated: bool = False
    risk_factors: List[RiskFactor] = field(default_factory=list)
    matched_facilities: List[Facility] = field(default_factory=list)
    clarifying_questions: List[str] = field(default_factory=list)
    extraction: Optional[ExtractionResult] = None
    sbar_summary: str = ""


def detect_flags(symptom_text: str) -> Dict[str, bool]:
    """Negation-aware, multilingual, word-boundary flag detection."""
    res = extract_clinical_signals(symptom_text=symptom_text, feature_columns=())
    return res.flags


def evaluate_risk_factors(
    flags: Dict[str, bool],
    answers: Dict[str, bool],
    age: int,
    pregnant: bool,
    duration_days: Optional[int] = None,
    temp_c: Optional[float] = None,
    pain_scale: int = 0,
) -> Tuple[int, List[RiskFactor], bool]:
    """Compute transparent risk factors, numeric score, and hard red-flag status."""
    factors: List[RiskFactor] = []
    is_pregnant = bool(pregnant or flags.get("pregnant"))

    def add(code: str, reason: str, points: int, category: str, red_flag: bool = False) -> None:
        factors.append(RiskFactor(code=code, reason=reason, points=points, category=category, is_red_flag=red_flag))

    # --- 1. HARD RED FLAGS (any single red flag forces URGENT) ---
    if answers.get("difficulty_breathing") or flags.get("sob"):
        add("breathing", "Difficulty breathing or breathlessness is a critical emergency red flag.", 8, "RED_FLAG", True)

    if answers.get("chest_pain_now") or flags.get("chest_pain"):
        add("chest_pain", "Chest pain, pressure, or tightness requires urgent cardiac/respiratory evaluation.", 8, "RED_FLAG", True)

    if answers.get("confusion") or flags.get("confusion"):
        add("confusion", "Confusion, extreme drowsiness, or slurred speech is a neurological emergency sign.", 8, "RED_FLAG", True)

    if answers.get("fainting") or flags.get("fainting") or flags.get("seizure"):
        add("fainting_seizure", "Fainting, collapse, or seizure/convulsion requires immediate emergency care.", 8, "RED_FLAG", True)

    if answers.get("bleeding") or flags.get("bleeding"):
        add("bleeding", "Unusual bleeding (vomiting/coughing blood, bloody stool, or heavy bleeding) is an emergency sign.", 8, "RED_FLAG", True)

    if flags.get("one_sided_weakness"):
        add("stroke_sign", "One-sided body or facial weakness is a time-critical stroke warning sign.", 9, "RED_FLAG", True)

    has_fever = bool(
        answers.get("fever_high")
        or flags.get("fever")
        or flags.get("high_fever")
        or (temp_c is not None and temp_c >= 38.0)
    )
    has_stiff_neck = bool(answers.get("stiff_neck") or flags.get("stiff_neck"))
    has_severe_headache = bool(answers.get("severe_headache") or flags.get("severe_headache"))

    if has_stiff_neck and (has_fever or has_severe_headache):
        add("meningitis_sign", "Stiff neck combined with fever or severe headache is a meningitis red flag.", 9, "RED_FLAG", True)
    elif has_stiff_neck:
        add("stiff_neck", "Neck stiffness requires timely clinical review.", 4, "MODERATE", False)

    if temp_c is not None and temp_c >= 40.0:
        add("hyperpyrexia", f"Measured temperature ({temp_c:.1f}°C) indicates dangerous hyperpyrexia (≥40°C).", 8, "RED_FLAG", True)

    # Obstetric danger signs (WHO maternal triage)
    if is_pregnant and (has_severe_headache or flags.get("vision_changes") or flags.get("abd_pain")):
        add("obstetric_danger", "Severe headache, vision changes, or abdominal pain during pregnancy can signal pre-eclampsia or obstetric emergency.", 8, "RED_FLAG", True)

    # Pediatric IMCI danger signs (children <= 5)
    unable_to_drink = bool(answers.get("unable_to_drink") or flags.get("unable_to_drink"))
    if age <= 5 and unable_to_drink:
        add("pediatric_imci_fluid", "A young child (≤5 years) unable to drink or breastfeed is a WHO IMCI urgent danger sign.", 8, "RED_FLAG", True)
    elif age <= 5 and temp_c is not None and temp_c >= 39.5:
        add("pediatric_high_fever", f"Very high fever ({temp_c:.1f}°C) in a child ≤5 years needs urgent evaluation.", 8, "RED_FLAG", True)

    # --- 2. MODERATE / CLINIC CLINICAL INDICATORS ---
    if unable_to_drink and age > 5:
        add("unable_to_drink", "Inability to drink or keep fluids down carries a high risk of severe dehydration.", 5, "MODERATE", False)

    if answers.get("fever_high") or flags.get("high_fever") or (temp_c is not None and 39.0 <= temp_c < 40.0):
        temp_note = f" ({temp_c:.1f}°C)" if temp_c is not None else ""
        add("high_fever", f"High fever{temp_note} warrants prompt infection testing (e.g., Malaria RDT).", 3, "MODERATE", False)
    elif has_fever:
        add("fever", "Fever suggests an active infection that should be monitored or tested.", 2, "MODERATE", False)

    if answers.get("fever_days_3plus") or (has_fever and duration_days is not None and duration_days >= 3):
        days_note = f" ({duration_days} days)" if duration_days is not None and duration_days >= 3 else " (≥3 days)"
        add("prolonged_fever", f"Persistent fever{days_note} requires clinician evaluation and diagnostic testing.", 3, "MODERATE", False)

    if has_severe_headache and not (is_pregnant or has_stiff_neck):
        if has_fever:
            add("severe_headache_fever", "Severe headache accompanied by fever needs urgent/prompt clinical assessment.", 5, "MODERATE", False)
        else:
            add("severe_headache", "Sudden or severe headache requires medical assessment to rule out serious causes.", 4, "MODERATE", False)
    elif flags.get("headache") and not has_severe_headache:
        add("headache", "Headache noted alongside reported symptoms.", 1, "MODERATE", False)

    if answers.get("persistent_vomiting"):
        add("persistent_vomiting", "Persistent vomiting rapidly increases dehydration risk.", 3, "MODERATE", False)
    elif flags.get("vomiting"):
        add("vomiting", "Vomiting increases risk of fluid loss; prioritize oral rehydration.", 2, "MODERATE", False)

    if answers.get("diarrhea_many"):
        add("frequent_diarrhea", "Frequent watery diarrhea can cause rapid dehydration — start ORS immediately.", 3, "MODERATE", False)
    elif flags.get("diarrhea"):
        add("diarrhea", "Diarrhea reported — hydrate with clean fluids or ORS.", 2, "MODERATE", False)

    if flags.get("jaundice"):
        add("jaundice", "Yellowing of eyes or skin (jaundice) requires timely liver/malaria evaluation.", 4, "MODERATE", False)

    if flags.get("abd_pain"):
        if flags.get("severe_pain") or pain_scale >= 8:
            add("severe_abd_pain", "Severe abdominal pain requires prompt hands-on clinical examination.", 5, "MODERATE", False)
        else:
            add("abd_pain", "Abdominal pain noted; monitor for worsening tenderness or fever.", 2, "MODERATE", False)

    if pain_scale >= 8 and not any(f.code == "severe_abd_pain" for f in factors):
        add("high_pain", f"High self-reported pain severity ({pain_scale}/10) warrants clinical evaluation.", 3, "MODERATE", False)

    if duration_days is not None and duration_days >= 7 and not has_fever:
        add("chronic_duration", f"Symptoms lasting {duration_days} days warrant a clinic checkup.", 2, "MODERATE", False)

    # --- 3. VULNERABILITY MULTIPLIERS ---
    if age <= 5:
        add("young_child", "Children aged 5 or under deteriorate faster and require a lower care threshold.", 2, "VULNERABILITY", False)
    elif age >= 65:
        add("older_adult", "Older adults (≥65) face higher risk of complications from infections or dehydration.", 2, "VULNERABILITY", False)

    if is_pregnant:
        add("pregnancy", "Pregnancy requires earlier clinical review to protect both mother and baby.", 2, "VULNERABILITY", False)

    raw_score = sum(f.points for f in factors)
    red_flag_triggered = any(f.is_red_flag for f in factors)
    return raw_score, factors, red_flag_triggered


def risk_score(flags: Dict[str, bool], answers: Dict[str, bool], age: int, pregnant: bool) -> Tuple[int, List[str]]:
    """Backward-compatible helper returning `(score, reasons)`."""
    score, factors, _ = evaluate_risk_factors(flags=flags, answers=answers, age=age, pregnant=pregnant)
    return score, [f.reason for f in factors]


def _compute_acuity_index(level: str, raw_score: int, red_flag_count: int) -> int:
    """Map triage level and raw points to an intuitive 0–100 clinical acuity index."""
    if level == "URGENT":
        base = 76 + min(red_flag_count * 7, 16) + min(max(raw_score - 8, 0), 8)
        return min(100, max(75, base))
    if level == "CLINIC":
        return min(70, max(40, 34 + raw_score * 4))
    return min(34, max(8, 8 + raw_score * 7))


def _suggest_clarifying_questions(
    flags: Dict[str, bool],
    answers: Dict[str, bool],
    age: int,
    sex: str,
    pregnant: bool,
    ml_predictions: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Generate targeted follow-up questions to help the patient or VHT refine assessment."""
    questions: List[str] = []

    if flags.get("fever") or answers.get("fever_high"):
        if not answers.get("fever_days_3plus"):
            questions.append("How many days has the fever lasted, and does it spike with chills or sweating?")
        questions.append("Have you had a Malaria Rapid Diagnostic Test (RDT) in the past 48 hours?")
    if flags.get("cough"):
        questions.append("Has the cough lasted more than 2 weeks, or produced bloody/rust-colored phlegm?")
    if flags.get("vomiting") or flags.get("diarrhea"):
        questions.append("Are you able to sip Oral Rehydration Salts (ORS) and pass normal amounts of urine?")
    if flags.get("headache") and not (answers.get("stiff_neck") or flags.get("stiff_neck")):
        questions.append("Is the headache accompanied by neck stiffness, confusion, or sensitivity to bright light?")
    if sex == "Female" and 12 <= age <= 50 and not pregnant and (flags.get("abd_pain") or flags.get("vomiting")):
        questions.append("Could there be any chance of pregnancy or a missed period?")
    if age <= 5:
        questions.append("Is the child drinking/breastfeeding normally, alert, and making wet diapers?")

    # Pull top missing hallmark symptoms from top ML candidate if available
    if ml_predictions:
        top = ml_predictions[0]
        missing = top.get("missing_hallmarks", [])[:2]
        if missing:
            formatted = ", ".join(s.replace("_", " ") for s in missing)
            questions.append(f"Are you also experiencing {formatted}?")

    return list(dict.fromkeys(questions))[:4]


def build_sbar_summary(
    symptom_text: str,
    age: int,
    sex: str,
    pregnant: bool,
    duration_days: Optional[int],
    temp_c: Optional[float],
    pain_scale: int,
    triage_level: str,
    acuity_score: int,
    reasons: List[str],
    matched_features: List[str],
    negated_terms: List[str],
    ml_predictions: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Create a concise clinician-ready SBAR (Situation, Background, Assessment, Recommendation) note."""
    preg_str = ", Pregnant" if pregnant else ""
    vitals_parts = []
    if temp_c is not None:
        vitals_parts.append(f"Temp: {temp_c:.1f}°C")
    if duration_days is not None:
        vitals_parts.append(f"Duration: {duration_days} day(s)")
    if pain_scale > 0:
        vitals_parts.append(f"Pain: {pain_scale}/10")
    vitals_str = " | ".join(vitals_parts) if vitals_parts else "Not recorded"

    ml_lines = "Insufficient specific ML indicators matched."
    if ml_predictions:
        ml_lines = "; ".join(
            f"{p['condition']} ({p['probability'] * 100:.0f}%)" for p in ml_predictions[:3]
        )

    matched_str = ", ".join(f.replace("_", " ") for f in matched_features) if matched_features else "None"
    neg_str = ", ".join(negated_terms) if negated_terms else "None explicitly stated"
    reasons_md = "\n".join(f"- {r}" for r in reasons)

    return (
        f"### HealthMate AI — Clinical Triage Handoff (SBAR)\n\n"
        f"**S — Situation:** {age}-year-old {sex}{preg_str} presenting with: "
        f"\"{symptom_text.strip() or 'Structured symptom intake'}\"\n\n"
        f"**B — Background & Vitals:** {vitals_str}\n"
        f"- Extracted indicators: {matched_str}\n"
        f"- Explicitly denied/negated: {neg_str}\n\n"
        f"**A — Assessment (Decision Support Only — Not a Diagnosis):**\n"
        f"- Triage Tier: **{triage_level}** (Clinical Acuity Index: **{acuity_score}/100**)\n"
        f"- Top ML Statistical Signals: {ml_lines}\n"
        f"- Triggered Clinical Factors:\n{reasons_md}\n\n"
        f"**R — Recommendation:** Evaluate per **{triage_level}** pathway. Confirm with physical exam and bedside diagnostics.\n"
    )


def triage(
    symptom_text: str,
    age: int,
    sex: str,
    pregnant: bool,
    answers: Dict[str, bool],
    *,
    language: str = "English",
    region: str = "All Regions",
    duration_days: Optional[int] = None,
    temp_c: Optional[float] = None,
    pain_scale: int = 0,
    selected_chips: Optional[List[str]] = None,
    feature_columns: Optional[List[str]] = None,
    ml_predictions: Optional[List[Dict[str, Any]]] = None,
    extraction: Optional[ExtractionResult] = None,
) -> TriageResult:
    """Run safety-first clinical triage with optional ML cross-check and full localization."""
    if extraction is None:
        extraction = extract_clinical_signals(
            symptom_text=symptom_text,
            feature_columns=feature_columns or (),
            answers=answers,
            selected_chips=selected_chips,
        )

    eff_duration = duration_days if duration_days is not None else extraction.parsed_duration_days
    eff_temp = temp_c if temp_c is not None else extraction.parsed_temp_c

    raw_score, factors, red_flag_triggered = evaluate_risk_factors(
        flags=extraction.flags,
        answers=answers or {},
        age=int(age),
        pregnant=bool(pregnant),
        duration_days=eff_duration,
        temp_c=eff_temp,
        pain_scale=int(pain_scale),
    )

    # Determine base level — hard red-flag rule ALWAYS escalates to URGENT
    if red_flag_triggered or raw_score >= 8:
        level = "URGENT"
    elif raw_score >= 4:
        level = "CLINIC"
    else:
        level = "SELF_CARE"

    # Cross-check calibrated ML top prediction urgency floor (never downgrades, only safety-escalates)
    ml_escalated = False
    if ml_predictions:
        top = ml_predictions[0]
        top_prob = float(top.get("probability", 0.0))
        top_matches = int(top.get("matched_count", 0))
        cond_info = get_condition_info(top["condition"])

        if cond_info.urgency_floor == "URGENT" and top_prob >= 0.35 and top_matches >= 2 and level != "URGENT":
            level = "URGENT"
            ml_escalated = True
            factors.insert(
                0,
                RiskFactor(
                    code="ml_urgent_floor",
                    reason=f"Symptom pattern strongly overlaps with high-acuity condition ({cond_info.name}, {top_prob * 100:.0f}% signal) — safety-escalated to urgent evaluation.",
                    points=6,
                    category="ML_SAFETY",
                    is_red_flag=True,
                ),
            )
            raw_score += 6
            red_flag_triggered = True
        elif cond_info.urgency_floor == "CLINIC" and top_prob >= 0.40 and top_matches >= 2 and level == "SELF_CARE":
            level = "CLINIC"
            ml_escalated = True
            factors.append(
                RiskFactor(
                    code="ml_clinic_floor",
                    reason=f"Symptom pattern aligns with a condition requiring clinical testing ({cond_info.name}, {top_prob * 100:.0f}% signal).",
                    points=2,
                    category="ML_SAFETY",
                    is_red_flag=False,
                ),
            )
            raw_score += 2

    txt = get_text(language)
    title_map = {
        "URGENT": txt["urgent_title"],
        "CLINIC": txt["clinic_title"],
        "SELF_CARE": txt["self_care_title"],
    }
    title = title_map[level]
    advice = get_advice(language, level)
    disclaimers = get_disclaimers(language)

    red_flag_count = sum(1 for f in factors if f.is_red_flag)
    acuity_score = _compute_acuity_index(level, raw_score, red_flag_count)

    # Sort factors so red flags appear first
    factors_sorted = sorted(factors, key=lambda f: (not f.is_red_flag, -f.points))
    reasons = list(dict.fromkeys(f.reason for f in factors_sorted))[:8]
    if not reasons:
        reasons = ["No immediate danger signs or high-risk factors were detected from the information provided."]

    matched_facilities = recommend_facilities(level, region=region)
    suggested_facilities = [f"{fac.name} — {fac.tier} ({fac.region})" for fac in matched_facilities]

    clarifying = _suggest_clarifying_questions(
        flags=extraction.flags,
        answers=answers or {},
        age=int(age),
        sex=sex,
        pregnant=bool(pregnant or extraction.flags.get("pregnant")),
        ml_predictions=ml_predictions,
    )

    sbar = build_sbar_summary(
        symptom_text=symptom_text,
        age=int(age),
        sex=sex,
        pregnant=bool(pregnant or extraction.flags.get("pregnant")),
        duration_days=eff_duration,
        temp_c=eff_temp,
        pain_scale=int(pain_scale),
        triage_level=level,
        acuity_score=acuity_score,
        reasons=reasons,
        matched_features=extraction.matched_ml_features,
        negated_terms=extraction.negated_terms,
        ml_predictions=ml_predictions,
    )

    return TriageResult(
        level=level,
        title=title,
        reasons=reasons,
        advice=advice,
        disclaimers=disclaimers,
        suggested_facilities=suggested_facilities,
        acuity_score=acuity_score,
        raw_score=raw_score,
        red_flag_triggered=red_flag_triggered,
        ml_escalated=ml_escalated,
        risk_factors=factors_sorted,
        matched_facilities=matched_facilities,
        clarifying_questions=clarifying,
        extraction=extraction,
        sbar_summary=sbar,
    )
