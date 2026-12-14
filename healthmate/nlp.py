"""Negation-aware, word-boundary, multilingual clinical symptom NLP extractor.

Handles English, Luganda, Swahili, and Runyankole/Rukiga free text, extracts:
- Clinical triage flags (with NegEx-style negation filtering)
- Canonical ML feature indicators (131 features) with colloquial synonym + fuzzy matching
- Duration (days) and fever temperature (°C / °F) parsed from free text
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from healthmate.i18n import MULTILINGUAL_TO_ENGLISH, NEGATION_PREFIXES


# Triage flag keyword groups (matched with word boundaries + negation filtering)
TRIAGE_KEYWORDS: Dict[str, List[str]] = {
    "fever": [
        "fever", "high fever", "mild fever", "pyrexia", "high temperature", "high temp",
        "burning hot", "feeling hot", "feels hot", "feverish", "febrile",
    ],
    "high_fever": [
        "high fever", "very high fever", "burning hot", "extremely hot", "hyperpyrexia",
    ],
    "chills": ["chills", "shivering", "rigors", "shaking chills"],
    "cough": ["cough", "coughing", "dry cough", "wet cough", "productive cough"],
    "chest_pain": [
        "chest pain", "chest tightness", "tightness in chest", "tight chest",
        "pressure in chest", "chest pressure", "pain in chest", "chest discomfort",
        "crushing chest", "angina",
    ],
    "sob": [
        "shortness of breath", "short of breath", "can't breathe", "cannot breathe",
        "cant breathe", "breathless", "breathlessness", "difficulty breathing",
        "hard to breathe", "trouble breathing", "gasping", "labored breathing",
        "wheezing", "fast breathing", "rapid breathing",
    ],
    "abd_pain": [
        "abdominal pain", "stomach pain", "tummy pain", "belly pain",
        "stomach ache", "stomachache", "cramps in stomach", "epigastric pain",
    ],
    "vomiting": [
        "vomit", "vomiting", "vomited", "throwing up", "threw up", "retching", "emesis",
    ],
    "diarrhea": [
        "diarrhea", "diarrhoea", "loose stool", "loose stools", "watery stool",
        "watery stools", "running stomach", "runny stomach",
    ],
    "headache": ["headache", "migraine", "head pain", "head ache", "throbbing head"],
    "severe_headache": [
        "severe headache", "worst headache", "thunderclap headache", "splitting headache",
        "unbearable headache", "blinding headache",
    ],
    "stiff_neck": ["stiff neck", "neck stiffness", "cannot bend neck", "rigid neck"],
    "pregnant": ["pregnant", "pregnancy", "expecting a baby", "gestation"],
    "bleeding": [
        "bleeding", "hemorrhage", "haemorrhage", "blood in stool", "bloody stool",
        "vomiting blood", "coughing blood", "blood in sputum", "spitting blood",
        "vaginal bleeding", "bleeding heavily", "heavy bleeding", "black tarry stool",
    ],
    "fainting": [
        "faint", "fainted", "fainting", "collapsed", "collapse", "passed out",
        "blacked out", "syncope", "loss of consciousness", "unconscious",
    ],
    "seizure": [
        "seizure", "seizures", "convulsion", "convulsions", "fitting", "fits",
    ],
    "confusion": [
        "confused", "confusion", "disoriented", "delirious", "drowsy", "very drowsy",
        "not responding", "unresponsive", "altered mental", "slurred speech",
        "hard to wake", "coma",
    ],
    "unable_to_drink": [
        "unable to drink", "cannot drink", "can't drink", "cannot keep fluids",
        "can't keep fluids", "unable to keep fluids", "refusing to drink",
        "refusing to feed", "cannot breastfeed", "not drinking",
    ],
    "vision_changes": [
        "blurred vision", "blurry vision", "double vision", "vision loss",
        "visual disturbances", "seeing spots",
    ],
    "one_sided_weakness": [
        "weakness on one side", "one sided weakness", "weakness of one body side",
        "face drooping", "facial droop", "arm weakness", "paralysis", "paralyzed",
    ],
    "jaundice": [
        "yellow eyes", "yellowing of eyes", "yellow skin", "yellowish skin", "jaundice",
    ],
    "severe_pain": ["severe pain", "unbearable pain", "excruciating", "worst pain", "intense pain"],
}

# Colloquial English phrases -> canonical ML feature names (131 cleaned features)
SYNONYM_TO_ML_FEATURES: Dict[str, List[str]] = {
    "fever": ["high_fever"],  # refined contextually if "mild fever" is present
    "mild fever": ["mild_fever"],
    "low grade fever": ["mild_fever"],
    "low-grade fever": ["mild_fever"],
    "high fever": ["high_fever"],
    "burning hot": ["high_fever"],
    "high temp": ["high_fever"],
    "high temperature": ["high_fever"],
    "chills": ["chills"],
    "shivering": ["shivering", "chills"],
    "sweating": ["sweating"],
    "night sweats": ["sweating"],
    "headache": ["headache"],
    "migraine": ["headache"],
    "head pain": ["headache"],
    "body ache": ["muscle_pain", "malaise"],
    "body aches": ["muscle_pain", "malaise"],
    "body pain": ["muscle_pain", "joint_pain"],
    "body weakness": ["fatigue", "muscle_weakness"],
    "weakness": ["fatigue", "muscle_weakness"],
    "tired": ["fatigue"],
    "tiredness": ["fatigue"],
    "exhausted": ["fatigue"],
    "drowsy": ["lethargy"],
    "sleepy": ["lethargy"],
    "chest pain": ["chest_pain"],
    "chest tightness": ["chest_pain"],
    "tight chest": ["chest_pain"],
    "tightness in chest": ["chest_pain"],
    "chest pressure": ["chest_pain"],
    "pressure in chest": ["chest_pain"],
    "heartburn": ["acidity", "chest_pain"],
    "acid reflux": ["acidity", "indigestion"],
    "difficulty breathing": ["breathlessness"],
    "shortness of breath": ["breathlessness"],
    "short of breath": ["breathlessness"],
    "can't breathe": ["breathlessness"],
    "cannot breathe": ["breathlessness"],
    "cant breathe": ["breathlessness"],
    "trouble breathing": ["breathlessness"],
    "hard to breathe": ["breathlessness"],
    "wheezing": ["breathlessness"],
    "breathless": ["breathlessness"],
    "coughing": ["cough"],
    "cough": ["cough"],
    "coughing blood": ["blood_in_sputum", "cough"],
    "spitting blood": ["blood_in_sputum"],
    "sputum": ["phlegm", "mucoid_sputum"],
    "mucus": ["phlegm"],
    "sore throat": ["throat_irritation"],
    "stuffy nose": ["congestion"],
    "blocked nose": ["congestion"],
    "sneezing": ["continuous_sneezing"],
    "throwing up": ["vomiting"],
    "threw up": ["vomiting"],
    "vomit": ["vomiting"],
    "vomited": ["vomiting"],
    "vomiting": ["vomiting"],
    "vomiting blood": ["stomach_bleeding", "vomiting"],
    "feeling sick": ["nausea", "malaise"],
    "nausea": ["nausea"],
    "nauseous": ["nausea"],
    "diarrhea": ["diarrhea"],
    "diarrhoea": ["diarrhea"],
    "loose stool": ["diarrhea"],
    "loose stools": ["diarrhea"],
    "watery stool": ["diarrhea"],
    "watery stools": ["diarrhea"],
    "running stomach": ["diarrhea"],
    "blood in stool": ["bloody_stool"],
    "bloody stool": ["bloody_stool"],
    "stomach pain": ["stomach_pain", "abdominal_pain"],
    "stomach ache": ["stomach_pain", "abdominal_pain"],
    "stomachache": ["stomach_pain", "abdominal_pain"],
    "tummy pain": ["stomach_pain", "abdominal_pain"],
    "belly pain": ["belly_pain", "abdominal_pain"],
    "abdominal pain": ["abdominal_pain"],
    "dehydrated": ["dehydration"],
    "dry mouth": ["dehydration"],
    "yellow eyes": ["yellowing_of_eyes"],
    "yellow skin": ["yellowish_skin"],
    "jaundice": ["yellowish_skin", "yellowing_of_eyes"],
    "dark pee": ["dark_urine"],
    "brown urine": ["dark_urine"],
    "burning urination": ["burning_micturition"],
    "painful urination": ["burning_micturition"],
    "burning pee": ["burning_micturition"],
    "pain when peeing": ["burning_micturition"],
    "frequent urination": ["polyuria", "continuous_feel_of_urine"],
    "peeing a lot": ["polyuria"],
    "smelly urine": ["foul_smell_of_urine"],
    "foul urine": ["foul_smell_of_urine"],
    "blurred vision": ["blurred_and_distorted_vision", "visual_disturbances"],
    "blurry vision": ["blurred_and_distorted_vision"],
    "eye pain": ["pain_behind_the_eyes"],
    "pain behind eyes": ["pain_behind_the_eyes"],
    "red eyes": ["redness_of_eyes"],
    "watery eyes": ["watering_from_eyes"],
    "dizzy": ["dizziness"],
    "dizziness": ["dizziness"],
    "lightheaded": ["dizziness"],
    "spinning": ["spinning_movements", "dizziness"],
    "vertigo": ["spinning_movements", "loss_of_balance"],
    "confused": ["altered_sensorium"],
    "confusion": ["altered_sensorium"],
    "slurred speech": ["slurred_speech"],
    "one sided weakness": ["weakness_of_one_body_side"],
    "weakness on one side": ["weakness_of_one_body_side"],
    "stiff neck": ["stiff_neck"],
    "rash": ["skin_rash"],
    "itchy": ["itching"],
    "itchiness": ["itching"],
    "pimples": ["pus_filled_pimples"],
    "blisters": ["blister"],
    "red spots": ["red_spots_over_body"],
    "swollen joints": ["swelling_joints"],
    "joint pain": ["joint_pain"],
    "muscle pain": ["muscle_pain"],
    "back pain": ["back_pain"],
    "neck pain": ["neck_pain"],
    "knee pain": ["knee_pain"],
    "fast heartbeat": ["fast_heart_rate", "palpitations"],
    "racing heart": ["fast_heart_rate", "palpitations"],
    "heart pounding": ["palpitations"],
    "cold hands": ["cold_hands_and_feet"],
    "cold feet": ["cold_hands_and_feet"],
    "swollen feet": ["swollen_legs", "swollen_extremities"],
    "swollen ankles": ["swollen_legs", "swollen_extremities"],
    "poor appetite": ["loss_of_appetite"],
    "not hungry": ["loss_of_appetite"],
    "no appetite": ["loss_of_appetite"],
    "very hungry": ["excessive_hunger", "increased_appetite"],
    "weight loss": ["weight_loss"],
    "losing weight": ["weight_loss"],
    "weight gain": ["weight_gain"],
    "irregular periods": ["abnormal_menstruation"],
    "gas": ["passage_of_gases"],
    "bloating": ["swelling_of_stomach", "distention_of_abdomen"],
    "swollen lymph nodes": ["swelled_lymph_nodes"],
    "swollen glands": ["swelled_lymph_nodes"],
}

# Map structured follow-up checkboxes directly into canonical ML features
CHECKBOX_TO_ML_FEATURES: Dict[str, List[str]] = {
    "difficulty_breathing": ["breathlessness"],
    "chest_pain_now": ["chest_pain"],
    "confusion": ["altered_sensorium"],
    "bleeding": ["stomach_bleeding"],  # general indicator if no specific bleeding text
    "stiff_neck": ["stiff_neck"],
    "fever_high": ["high_fever"],
    "severe_headache": ["headache"],
    "persistent_vomiting": ["vomiting"],
    "diarrhea_many": ["diarrhea"],
    "unable_to_drink": ["dehydration"],
}

WORD_NUMBERS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fourteen": 14,
}


@dataclass
class ExtractionResult:
    original_text: str
    normalized_text: str
    translated_phrases: List[Tuple[str, str]] = field(default_factory=list)
    flags: Dict[str, bool] = field(default_factory=dict)
    negated_terms: List[str] = field(default_factory=list)
    matched_ml_features: List[str] = field(default_factory=list)
    parsed_duration_days: Optional[int] = None
    parsed_temp_c: Optional[float] = None


def _compile_phrase_pattern(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(phrase.strip().lower())
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


def _split_clauses(text: str) -> List[str]:
    """Split text into sentence/conjunction clauses so negation scopes accurately."""
    # Split on punctuation or contrast conjunctions ('but', 'however', 'except', 'although', 'naye', 'lakini')
    clauses = re.split(
        r"[,.;!?\n]+|\b(?:but|however|although|except|yet|naye|lakini|kwonka)\b",
        text,
        flags=re.IGNORECASE,
    )
    return [c.strip() for c in clauses if c.strip()]


# Words that terminate a negation span because an affirmative clause or new symptom group begins
NEGATION_SCOPE_TERMINATORS = re.compile(
    r"(?<!\w)(?:"
    r"and|plus|with|also|just|only|now|still|instead|while|though|"
    r"i|he|she|they|we|patient|child|"
    r"have|has|had|having|experiencing|feeling|feels|getting|got|developed|"
    r"suffering|reports|reported|presenting|complains|"
    r"na|ne"
    r")(?!\w)",
    re.IGNORECASE,
)


def _is_negated_in_clause(clause: str, match_start: int) -> bool:
    """Check whether a local negation cue directly governs the matched symptom.

    Terminates negation scope whenever an affirmative clause boundary or additive
    conjunction (e.g., 'no fever and I have chest pain', 'no fever and difficulty breathing')
    appears between the negation cue and the symptom so emergencies are never swallowed.
    """
    prefix = clause[:match_start].lower()
    last_neg_end = -1
    for neg in NEGATION_PREFIXES:
        for m in re.finditer(rf"(?<!\w){re.escape(neg)}(?!\w)", prefix):
            if m.end() > last_neg_end:
                last_neg_end = m.end()

    if last_neg_end < 0:
        return False

    between = prefix[last_neg_end:].strip()
    if len(between) > 28 or len(between.split()) > 4:
        return False

    if between and NEGATION_SCOPE_TERMINATORS.search(between):
        return False

    return True


def translate_multilingual_text(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Translate known Luganda/Swahili/Runyankole phrases into English equivalents."""
    if not text:
        return "", []
    working = text.lower()
    translated_hits: List[Tuple[str, str]] = []
    # Match longest phrases first to avoid partial replacements
    for src in sorted(MULTILINGUAL_TO_ENGLISH.keys(), key=len, reverse=True):
        pattern = _compile_phrase_pattern(src)
        if pattern.search(working):
            target = MULTILINGUAL_TO_ENGLISH[src]
            working = pattern.sub(f" {target} ", working)
            translated_hits.append((src, target))
    working = re.sub(r"\s+", " ", working).strip()
    return working, translated_hits


def parse_duration_days(text: str) -> Optional[int]:
    """Extract symptom duration in days from phrases like 'for 4 days', 'since yesterday', '2 weeks'."""
    if not text:
        return None
    t = text.lower()
    if re.search(r"\b(since yesterday|yesterday)\b", t):
        return 1
    if re.search(r"\b(today|this morning|few hours|just started)\b", t):
        return 0
    # Numeric days / weeks
    m_weeks = re.search(r"\b(\d+)\s*(?:week|weeks|wk|wks)\b", t)
    if m_weeks:
        return int(m_weeks.group(1)) * 7
    m_days = re.search(r"\b(\d+)\s*(?:day|days)\b", t)
    if m_days:
        return int(m_days.group(1))
    # Word numbers: 'for four days', 'three weeks'
    for word, val in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\s*(?:week|weeks)\b", t):
            return val * 7
        if re.search(rf"\b{word}\s*(?:day|days)\b", t):
            return val
    if re.search(r"\b(a week|one week)\b", t):
        return 7
    return None


def parse_temperature_c(text: str) -> Optional[float]:
    """Extract temperature in °C (automatically converting °F if >= 95)."""
    if not text:
        return None
    # Match explicit C or F temperatures like 39.5 C, 39.5°C, 102.4F, 103 F
    m_f = re.search(r"\b(9[5-9](?:\.\d)?|10[0-8](?:\.\d)?)\s*°?\s*f\b", text, re.IGNORECASE)
    if m_f:
        f_val = float(m_f.group(1))
        return round((f_val - 32.0) * 5.0 / 9.0, 1)
    m_c = re.search(r"\b(3[5-9](?:\.\d)?|4[0-3](?:\.\d)?)\s*°?\s*c\b", text, re.IGNORECASE)
    if m_c:
        return float(m_c.group(1))
    # Match 'temp 39.5' or 'temperature of 40'
    m_ctx = re.search(r"(?:temp(?:erature)?|fever)\s*(?:of|is|at|:)?\s*(3[5-9](?:\.\d)?|4[0-3](?:\.\d)?)\b", text, re.IGNORECASE)
    if m_ctx:
        return float(m_ctx.group(1))
    return None


def _fuzzy_token_matches(tokens: Set[str], single_word_lookup: Dict[str, List[str]]) -> Set[str]:
    """Catch minor typos on single-word clinical terms (length >= 6, cutoff 0.86)."""
    matched: Set[str] = set()
    candidates = list(single_word_lookup.keys())
    for tok in tokens:
        if len(tok) < 6 or tok in single_word_lookup:
            continue
        close = difflib.get_close_matches(tok, candidates, n=1, cutoff=0.86)
        if close:
            for feat in single_word_lookup[close[0]]:
                matched.add(feat)
    return matched


def extract_clinical_signals(
    symptom_text: str,
    feature_columns: Iterable[str],
    answers: Optional[Dict[str, bool]] = None,
    selected_chips: Optional[List[str]] = None,
) -> ExtractionResult:
    """Parse free text (any of the 4 supported languages) + structured inputs cleanly."""
    feature_set = set(feature_columns)
    normalized_text, translated = translate_multilingual_text(symptom_text or "")
    clauses = _split_clauses(normalized_text)

    flags: Dict[str, bool] = {k: False for k in TRIAGE_KEYWORDS}
    negated: Set[str] = set()
    matched_features: Set[str] = set()

    # 1. Extract triage flags with clause-level negation awareness
    for flag, phrases in TRIAGE_KEYWORDS.items():
        for clause in clauses:
            for phrase in phrases:
                m = _compile_phrase_pattern(phrase).search(clause)
                if m:
                    if _is_negated_in_clause(clause, m.start()):
                        negated.add(phrase)
                    else:
                        flags[flag] = True

    # 2. Extract ML features directly by canonical column name + synonyms (negation-aware)
    mild_fever_seen = False
    high_fever_seen = False

    # Build lookup for single-word fuzzy matching
    single_word_lookup: Dict[str, List[str]] = {}
    for syn, feats in SYNONYM_TO_ML_FEATURES.items():
        if " " not in syn and len(syn) >= 6:
            single_word_lookup[syn] = [f for f in feats if f in feature_set]
    for col in feature_set:
        spaced = col.replace("_", " ")
        if " " not in spaced and len(spaced) >= 6 and spaced not in single_word_lookup:
            single_word_lookup[spaced] = [col]

    for clause in clauses:
        # Direct column name matching
        for col in feature_set:
            spaced = col.replace("_", " ")
            for candidate in (spaced, col):
                m = _compile_phrase_pattern(candidate).search(clause)
                if m:
                    if _is_negated_in_clause(clause, m.start()):
                        negated.add(spaced)
                    else:
                        matched_features.add(col)
                        if col == "mild_fever":
                            mild_fever_seen = True
                        elif col == "high_fever":
                            high_fever_seen = True

        # Synonym matching
        for syn, feats in SYNONYM_TO_ML_FEATURES.items():
            m = _compile_phrase_pattern(syn).search(clause)
            if m:
                if _is_negated_in_clause(clause, m.start()):
                    negated.add(syn)
                else:
                    if syn in ("mild fever", "low grade fever", "low-grade fever"):
                        mild_fever_seen = True
                    elif syn in ("high fever", "burning hot", "high temp", "high temperature"):
                        high_fever_seen = True
                    for feat in feats:
                        if feat in feature_set:
                            matched_features.add(feat)

        # Fuzzy single-word typo tolerance (only on non-negated tokens)
        raw_tokens = re.findall(r"[a-z]{6,}", clause.lower())
        non_negated_tokens: Set[str] = set()
        for tok in raw_tokens:
            m = _compile_phrase_pattern(tok).search(clause)
            if m and not _is_negated_in_clause(clause, m.start()):
                non_negated_tokens.add(tok)
        matched_features.update(_fuzzy_token_matches(non_negated_tokens, single_word_lookup))

    # Contextual fever disambiguation: if user said "mild fever" (and not "high fever"), prefer mild_fever
    if mild_fever_seen and not high_fever_seen and "high_fever" in matched_features:
        matched_features.discard("high_fever")
        if "mild_fever" in feature_set:
            matched_features.add("mild_fever")
    # If user wrote "mild headache and fever" (mild precedes sentence but not high fever)
    if re.search(r"\bmild\b", normalized_text) and not high_fever_seen and "high_fever" in matched_features:
        if "mild_fever" in feature_set and not (answers or {}).get("fever_high"):
            matched_features.discard("high_fever")
            matched_features.add("mild_fever")

    # 3. Merge structured follow-up checkboxes into ML features
    if answers:
        for ans_key, is_checked in answers.items():
            if not is_checked:
                continue
            for feat in CHECKBOX_TO_ML_FEATURES.get(ans_key, []):
                if feat in feature_set:
                    # Don't add stomach_bleeding if coughing blood / bloody stool already matched
                    if ans_key == "bleeding" and (
                        "blood_in_sputum" in matched_features or "bloody_stool" in matched_features
                    ):
                        continue
                    matched_features.add(feat)

    # 4. Merge interactive symptom chips directly into both ML features AND triage flags
    if selected_chips:
        for chip in selected_chips:
            if chip in feature_set:
                matched_features.add(chip)
            if chip == "breathlessness":
                flags["sob"] = True
            elif chip == "chest_pain":
                flags["chest_pain"] = True
            elif chip in ("high_fever", "mild_fever"):
                flags["fever"] = True
                if chip == "high_fever":
                    flags["high_fever"] = True
            elif chip == "vomiting":
                flags["vomiting"] = True
            elif chip == "diarrhea":
                flags["diarrhea"] = True
            elif chip == "headache":
                flags["headache"] = True
            elif chip == "stiff_neck":
                flags["stiff_neck"] = True
            elif chip in ("altered_sensorium", "coma", "slurred_speech"):
                flags["confusion"] = True
            elif chip in ("blood_in_sputum", "bloody_stool", "stomach_bleeding"):
                flags["bleeding"] = True
            elif chip == "weakness_of_one_body_side":
                flags["one_sided_weakness"] = True
            elif chip in ("yellowing_of_eyes", "yellowish_skin"):
                flags["jaundice"] = True
            elif chip in ("abdominal_pain", "stomach_pain", "belly_pain"):
                flags["abd_pain"] = True

    parsed_days = parse_duration_days(normalized_text)
    parsed_temp = parse_temperature_c(normalized_text)

    if parsed_temp is not None and parsed_temp >= 38.0:
        flags["fever"] = True
        if parsed_temp >= 39.0:
            flags["high_fever"] = True
            if "high_fever" in feature_set:
                matched_features.add("high_fever")
        elif "mild_fever" in feature_set and "high_fever" not in matched_features:
            matched_features.add("mild_fever")

    return ExtractionResult(
        original_text=symptom_text or "",
        normalized_text=normalized_text,
        translated_phrases=translated,
        flags=flags,
        negated_terms=sorted(negated),
        matched_ml_features=sorted(matched_features),
        parsed_duration_days=parsed_days,
        parsed_temp_c=parsed_temp,
    )
