"""Comprehensive automated test suite for HealthMate AI v2.0."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import joblib
import pytest

import triage_engine
from healthmate.i18n import SUPPORTED_LANGUAGES, get_text
from healthmate.llm import (
    LLMConfig,
    build_clinical_system_prompt,
    invoke_llm,
    resolve_api_key,
)
from healthmate.ml import (
    load_broad_reference_index,
    predict_conditions,
    search_broad_conditions,
)
from healthmate.nlp import extract_clinical_signals, parse_duration_days, parse_temperature_c
from healthmate.triage import triage
from healthmate.ui import load_svg_data_uri
from healthmate.ussd import USSDSession, format_compact_sms, process_sms_triage


@pytest.fixture(scope="module")
def model_bundle():
    assert os.path.exists("model.joblib"), "model.joblib must exist"
    return joblib.load("model.joblib")


# ------------------------------------------------------------------
# 1. BACKWARD COMPATIBILITY
# ------------------------------------------------------------------
def test_backward_compatible_triage_engine_exports():
    res = triage_engine.triage("mild cough", age=25, sex="Male", pregnant=False, answers={})
    assert isinstance(res, triage_engine.TriageResult)
    assert res.level in ("SELF_CARE", "CLINIC", "URGENT")
    assert len(res.advice) >= 1
    assert len(res.disclaimers) >= 1
    assert len(res.suggested_facilities) >= 1

    flags = triage_engine.detect_flags("fever and vomiting")
    assert flags["fever"] is True
    assert flags["vomiting"] is True

    score, reasons = triage_engine.risk_score(flags, {}, age=25, pregnant=False)
    assert score >= 4
    assert len(reasons) >= 2


# ------------------------------------------------------------------
# 2. HARD SINGLE-RED-FLAG SAFETY GUARANTEES
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,answers",
    [
        ("chest tightness and difficulty breathing", {}),  # Previously failed in v1!
        ("difficulty breathing", {}),                      # Single SOB text flag alone
        ("chest pain", {}),                                # Single chest pain alone
        ("I fainted today", {}),                           # Single fainting alone
        ("coughing blood", {}),                            # Single bleeding alone
        ("patient is confused and not responding", {}),    # Single confusion alone
        ("child had a convulsion", {}),                    # Seizure
        ("weakness on one side and slurred speech", {}),   # Stroke warning
        ("high fever and stiff neck", {}),                 # Meningitis red flag
        ("", {"chest_pain_now": True}),                    # Single checkbox alone
        ("", {"difficulty_breathing": True}),
        ("", {"bleeding": True}),
    ],
)
def test_single_red_flag_always_triggers_urgent(text, answers):
    res = triage(symptom_text=text, age=30, sex="Male", pregnant=False, answers=answers)
    assert res.level == "URGENT", f"Expected URGENT for text={text!r}, answers={answers!r}, got {res.level}"
    assert res.red_flag_triggered is True
    assert res.acuity_score >= 75


def test_obstetric_danger_sign_triggers_urgent():
    res = triage(
        symptom_text="severe headache and blurred vision",
        age=27,
        sex="Female",
        pregnant=True,
        answers={},
    )
    assert res.level == "URGENT"
    assert any(rf.code == "obstetric_danger" for rf in res.risk_factors)


def test_pediatric_imci_unable_to_drink_triggers_urgent():
    res = triage(
        symptom_text="diarrhea and unable to drink",
        age=3,
        sex="Female",
        pregnant=False,
        answers={},
    )
    assert res.level == "URGENT"
    assert any(rf.code == "pediatric_imci_fluid" for rf in res.risk_factors)


def test_hyperpyrexia_temp_triggers_urgent():
    res = triage(
        symptom_text="feeling very hot 40.3 C",
        age=25,
        sex="Male",
        pregnant=False,
        answers={},
    )
    assert res.level == "URGENT"
    assert any(rf.code == "hyperpyrexia" for rf in res.risk_factors)


def test_severe_headache_checkbox_works_without_text():
    # Fixes v1 bug where answers['severe_headache'] was ignored unless 'headache' was also in text
    res = triage(
        symptom_text="feeling unwell",
        age=30,
        sex="Male",
        pregnant=False,
        answers={"severe_headache": True},
    )
    assert res.level == "CLINIC"
    assert any(rf.code == "severe_headache" for rf in res.risk_factors)


# ------------------------------------------------------------------
# 3. NEGATION, WORD BOUNDARIES, DURATION & TEMPERATURE NLP
# ------------------------------------------------------------------
def test_negation_prevents_false_red_flags(model_bundle):
    ext = extract_clinical_signals(
        "mild runny nose, no chest pain, no fever, without difficulty breathing, denies bleeding",
        feature_columns=model_bundle["feature_columns"],
    )
    assert ext.flags["chest_pain"] is False
    assert ext.flags["fever"] is False
    assert ext.flags["sob"] is False
    assert ext.flags["bleeding"] is False
    assert len(ext.negated_terms) >= 3
    assert "chest_pain" not in ext.matched_ml_features
    assert "breathlessness" not in ext.matched_ml_features

    res = triage(
        "mild runny nose, no chest pain, no fever, without difficulty breathing",
        age=25,
        sex="Male",
        pregnant=False,
        answers={},
        extraction=ext,
    )
    assert res.level == "SELF_CARE"


def test_clause_scoped_negation_keeps_positive_clause(model_bundle):
    ext = extract_clinical_signals(
        "no chest pain, but I have high fever and vomiting",
        feature_columns=model_bundle["feature_columns"],
    )
    assert ext.flags["chest_pain"] is False
    assert ext.flags["fever"] is True
    assert ext.flags["vomiting"] is True
    assert "high_fever" in ext.matched_ml_features
    assert "vomiting" in ext.matched_ml_features


@pytest.mark.parametrize(
    "text,expected_flag,expected_feature",
    [
        ("no fever and I have chest pain", "chest_pain", "chest_pain"),
        ("no fever and difficulty breathing", "sob", "breathlessness"),
        ("no cough and experiencing severe chest tightness", "chest_pain", "chest_pain"),
        ("sina homa na kupumua kwa shida", "sob", "breathlessness"),
    ],
)
def test_mixed_negation_and_affirmative_emergency_never_swallowed(
    model_bundle, text, expected_flag, expected_feature
):
    ext = extract_clinical_signals(text, feature_columns=model_bundle["feature_columns"])
    assert ext.flags["fever"] is False
    assert ext.flags[expected_flag] is True
    assert expected_feature in ext.matched_ml_features

    res = triage(
        symptom_text=text,
        age=30,
        sex="Male",
        pregnant=False,
        answers={},
        extraction=ext,
    )
    assert res.level == "URGENT"
    assert res.red_flag_triggered is True


@pytest.mark.parametrize(
    "text",
    [
        "no fever and no chest pain",
        "no chest pain or shortness of breath",
        "neither vomiting nor diarrhea",
    ],
)
def test_explicit_coordinated_negations_remain_negated(model_bundle, text):
    ext = extract_clinical_signals(text, feature_columns=model_bundle["feature_columns"])
    assert ext.flags["chest_pain"] is False
    assert ext.flags["sob"] is False
    assert ext.flags["fever"] is False
    assert ext.flags["vomiting"] is False
    assert ext.flags["diarrhea"] is False
    res = triage(text, age=30, sex="Male", pregnant=False, answers={}, extraction=ext)
    assert res.level == "SELF_CARE"


def test_word_boundaries_prevent_substring_false_positives(model_bundle):
    ext = extract_clinical_signals(
        "I took a photo of a shot while sobbing",
        feature_columns=model_bundle["feature_columns"],
    )
    assert ext.flags["fever"] is False
    assert ext.flags["sob"] is False


def test_duration_and_temperature_parsing():
    assert parse_duration_days("fever for four days") == 4
    assert parse_duration_days("coughing for 2 weeks") == 14
    assert parse_duration_days("headache since yesterday") == 1
    assert parse_temperature_c("temp 39.6 C") == 39.6
    assert parse_temperature_c("fever 102.2 F") == 39.0


# ------------------------------------------------------------------
# 4. AUTHENTIC MULTILINGUAL SUPPORT (4 LANGUAGES)
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    "lang,text,expected_flag,expected_min_level",
    [
        ("Luganda", "omusujja ogw'amaanyi okumala ennaku nnya, okusesema", "fever", "CLINIC"),
        ("Luganda", "okulumwa mu kifuba n'okuziyira", "sob", "URGENT"),
        ("Swahili", "homa kali siku nne na kutapika", "vomiting", "CLINIC"),
        ("Swahili", "maumivu ya kifua na kupumua kwa shida", "chest_pain", "URGENT"),
        ("Runyankole/Rukiga", "omuswijja mwingi ebiro bina n'okusesema", "fever", "CLINIC"),
        ("Runyankole/Rukiga", "okubura omwoyo n'okuva eshagama", "bleeding", "URGENT"),
    ],
)
def test_multilingual_symptom_extraction_and_triage(
    model_bundle, lang, text, expected_flag, expected_min_level
):
    ext = extract_clinical_signals(text, feature_columns=model_bundle["feature_columns"])
    assert ext.flags[expected_flag] is True
    assert len(ext.translated_phrases) >= 1
    assert len(ext.matched_ml_features) >= 1

    res = triage(
        symptom_text=text,
        age=28,
        sex="Female",
        pregnant=False,
        answers={},
        language=lang,
        extraction=ext,
    )
    rank = {"SELF_CARE": 0, "CLINIC": 1, "URGENT": 2}
    assert rank[res.level] >= rank[expected_min_level]


def test_all_four_languages_have_complete_i18n_keys():
    en_keys = set(get_text("English").keys())
    for lang in SUPPORTED_LANGUAGES:
        assert set(get_text(lang).keys()) == en_keys


# ------------------------------------------------------------------
# 5. CALIBRATED ML ENSEMBLE, SAFETY FLOOR & 400-CONDITION RETRIEVAL
# ------------------------------------------------------------------
def test_model_artifact_compressed_and_clean(model_bundle):
    size_mb = os.path.getsize("model.joblib") / (1024 * 1024)
    assert size_mb < 5.0, f"Expected compressed artifact < 5 MB, got {size_mb:.2f} MB"
    assert len(model_bundle["feature_columns"]) == 131
    assert "fluid_overload.1" not in model_bundle["feature_columns"]
    assert "diarrhea" in model_bundle["feature_columns"]
    assert len(model_bundle["classes"]) == 41
    assert "model_card" in model_bundle
    assert len(model_bundle["model_card"]["benchmarks"]) == 6

    leak = model_bundle["model_card"]["leakage_audit"]
    assert leak["testing_csv_exact_overlap"] == 41
    assert leak["disjoint_overlap_verified"] == 0
    assert leak["disjoint_dev_rows"] + leak["disjoint_test_rows"] == leak["combined_unique_profiles"]
    assert leak["disjoint_test_rows"] >= 60


def test_ml_zero_match_guard(model_bundle):
    preds, sufficient = predict_conditions(model_bundle, [])
    assert sufficient is False
    assert preds == []


def test_ml_clinical_scenarios_rank_expected_conditions_high(model_bundle):
    # Malaria classic symptoms
    ext_malaria = extract_clinical_signals(
        "high fever, chills, sweating, vomiting, headache, nausea",
        feature_columns=model_bundle["feature_columns"],
    )
    preds_m, ok_m = predict_conditions(model_bundle, ext_malaria.matched_ml_features, top_k=3)
    assert ok_m is True
    assert "Malaria" in [p["condition"] for p in preds_m]

    # Heart Attack symptoms (colloquial phrasing!)
    ext_heart = extract_clinical_signals(
        "chest tightness, sweating, vomiting, difficulty breathing",
        feature_columns=model_bundle["feature_columns"],
    )
    assert "chest_pain" in ext_heart.matched_ml_features
    assert "breathlessness" in ext_heart.matched_ml_features
    preds_h, ok_h = predict_conditions(model_bundle, ext_heart.matched_ml_features, top_k=3)
    assert ok_h is True
    assert "Heart Attack (Acute Coronary Syndrome)" in [p["condition"] for p in preds_h]


def test_ml_safety_floor_prevents_dangerous_downgrade(model_bundle):
    # Even if raw text lacked explicit red-flag keywords, strong ML signal for an URGENT floor escalates
    fake_ml = [
        {
            "condition": "Stroke / Brain Hemorrhage",
            "probability": 0.65,
            "matched_count": 3,
            "missing_hallmarks": [],
        }
    ]
    res = triage(
        symptom_text="mild discomfort",
        age=55,
        sex="Male",
        pregnant=False,
        answers={},
        ml_predictions=fake_ml,
    )
    assert res.level == "URGENT"
    assert res.ml_escalated is True


def test_broad_400_condition_tfidf_search():
    idx = load_broad_reference_index()
    assert idx is not None
    assert len(idx.df) == 400
    hits = search_broad_conditions(idx, "palpitations sweating dizziness shortness of breath", [])
    assert len(hits) >= 1
    assert any("Panic disorder" in h["name"] for h in hits)


# ------------------------------------------------------------------
# 6. USSD & SMS FEATURE-PHONE ENGINE
# ------------------------------------------------------------------
def test_ussd_session_full_flow_urgent_and_self_care():
    sess = USSDSession()
    assert "Select Language" in sess.render_screen()
    sess.handle_input("1")  # English
    sess.handle_input("2")  # Chest / Breathing
    sess.handle_input("1")  # Hard breathing / Chest pain (RED FLAG)
    out = sess.handle_input("2")  # Adult
    assert sess.completed is True
    assert sess.final_level == "URGENT"
    assert len(out) <= 160
    assert "999" in out

    sess.reset()
    sess.handle_input("2")  # Luganda
    sess.handle_input("6")  # Skin / Other
    sess.handle_input("4")  # None of danger signs
    out_mild = sess.handle_input("2")  # Adult
    assert sess.completed is True
    assert sess.final_level == "SELF_CARE"
    assert len(out_mild) <= 160


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_sms_responses_always_fit_single_gsm_segment(lang):
    for lvl in ("URGENT", "CLINIC", "SELF_CARE"):
        msg = format_compact_sms(lvl, 85, lang)
        assert 40 <= len(msg) <= 160

    reply, level, acuity, nbytes = process_sms_triage(
        "chest pain and difficulty breathing", age=40, language=lang
    )
    assert level == "URGENT"
    assert len(reply) <= 160
    assert nbytes <= 180


# ------------------------------------------------------------------
# 7. LLM COPILOT GUARDRAILS & DISPATCH (MOCKED)
# ------------------------------------------------------------------
def test_llm_system_prompt_enforces_urgent_guardrail():
    prompt = build_clinical_system_prompt("Luganda", "URGENT")
    assert "NEVER downgrade an URGENT" in prompt
    assert "Luganda" in prompt


def test_llm_resolve_api_key_priority(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    assert resolve_api_key("gemini", user_key="ui-key") == "ui-key"
    assert resolve_api_key("gemini", user_key="") == "env-key"


def test_llm_gemini_dispatch_mocked():
    from healthmate.llm import invoke_llm_with_fallback

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Mocked clinical guidance"}]}}]
    }
    cfg = LLMConfig(provider="gemini", api_key="test-key", model="gemini-3.5-flash-lite")
    with patch("healthmate.llm.requests.post", return_value=fake_resp) as mock_post:
        out = invoke_llm(cfg, "system prompt", [{"role": "user", "content": "hello"}])
    assert out == "Mocked clinical guidance"
    assert mock_post.called

    # Verify automatic fallback from cloud failure -> Local Ollama when Ollama is online
    with patch("healthmate.llm.invoke_llm", side_effect=[RuntimeError("network down"), "Ollama offline reply"]), \
         patch("healthmate.llm.check_ollama_available", return_value=["llama3.2"]):
        reply, used = invoke_llm_with_fallback(cfg, "sys", [{"role": "user", "content": "hi"}])
    assert reply == "Ollama offline reply"
    assert "Ollama" in used


def test_all_four_ui_themes_generate_clean_css_and_charts():
    from healthmate.ui import UI_THEMES, build_acuity_gauge, get_custom_css

    assert set(UI_THEMES.keys()) == {"clinical_teal", "minimalist", "east_africa", "dark_command"}
    for tid in UI_THEMES:
        css = get_custom_css(theme_id=tid, lite_mode=False)
        assert "<style>" in css and "</style>" in css
        for line in css.splitlines():
            assert line == line.lstrip()
            assert line.strip() != ""
        fig = build_acuity_gauge(82, "URGENT", theme_id=tid)
        assert fig is not None


# ------------------------------------------------------------------
# 8. SVG BRANDING HELPER
# ------------------------------------------------------------------
def test_svg_logo_loads_clean_data_uri():
    import base64
    from healthmate.ui import load_svg_favicon_uri, render_hero_header

    uri = load_svg_data_uri("Logo-Head.svg")
    assert uri.startswith("data:image/svg+xml;base64,")
    assert len(uri) > 1000

    fav_uri = load_svg_favicon_uri("Logo-Head.svg")
    assert fav_uri.startswith("data:image/svg+xml;base64,")
    decoded_fav = base64.b64decode(fav_uri.split(",", 1)[1]).decode("utf-8")
    assert "<rect" not in decoded_fav, "Favicon must have a transparent background without a white rect"
    assert 'viewBox="154 288 660 660"' in decoded_fav

    # Verify hero HTML has zero leading indentation / blank lines (prevents Streamlit Markdown code-block bug)
    hero_html = render_hero_header(
        logo_icon_uri=uri,
        title="HealthMate AI",
        subtitle="Test subtitle",
        mode_badge="Offline Edge Mode",
        is_hybrid=False,
        language_badge="English",
        lite_mode=False,
    )
    for line in hero_html.splitlines():
        assert line == line.lstrip(), f"Indented HTML line could trigger Markdown code block: {line!r}"
        assert line.strip() != "", "Blank line inside HTML block"


# ------------------------------------------------------------------
# 9. STREAMLIT END-TO-END UI INTEGRATION TESTS (AppTest)
# ------------------------------------------------------------------
def test_streamlit_app_renders_and_runs_clinical_scenarios():
    from streamlit.testing.v1 import AppTest

    with patch("healthmate.llm.generate_copilot_brief", return_value="Mocked live clinical brief"):
        at = AppTest.from_file("app.py", default_timeout=45)
        at.run()
        assert not at.exception, f"Initial render failed: {at.exception}"

        # Click 'Luganda Malaria' preset (2nd preset button)
        malaria_btn = [b for b in at.button if "Luganda Malaria" in b.label][0]
        malaria_btn.click().run()
        assert not at.exception
        assert at.session_state["language"] == "Luganda"
        assert "omusujja" in at.session_state["symptom_text"]

        # Click primary Run Triage button
        run_btn = [b for b in at.button if "Obulagirizi" in b.label][0]
        run_btn.click().run()
        assert not at.exception
        assessment = at.session_state["last_assessment"]
        assert assessment is not None
        assert assessment["triage"].level in ("CLINIC", "URGENT")
        assert any(p["condition"] == "Malaria" for p in assessment["ml_predictions"][:3])

        # Click 'Cardiac Urgent' preset and run
        cardiac_btn = [b for b in at.button if "Cardiac Urgent" in b.label][0]
        cardiac_btn.click().run()
        assert not at.exception
        run_btn_en = [b for b in at.button if "Run Clinical Triage" in b.label][0]
        run_btn_en.click().run()
        assert not at.exception
        cardiac_assess = at.session_state["last_assessment"]
        assert cardiac_assess["triage"].level == "URGENT"
        assert cardiac_assess["triage"].acuity_score >= 80
        assert any("Heart Attack" in p["condition"] for p in cardiac_assess["ml_predictions"][:3])

        # Click Reset button and verify clean state reset (fixes v1 nested button bug!)
        reset_btn = [b for b in at.button if "Start New Assessment" in b.label][0]
        reset_btn.click().run()
        assert not at.exception
        assert at.session_state["last_assessment"] is None
        assert at.session_state["symptom_text"] == ""
        assert at.session_state["chk_chest_pain_now"] is False

        # Test Mild Cold (+Negation) scenario
        mild_btn = [b for b in at.button if "Mild Cold" in b.label][0]
        mild_btn.click().run()
        run_btn_en = [b for b in at.button if "Run Clinical Triage" in b.label][0]
        run_btn_en.click().run()
        assert not at.exception
        mild_assess = at.session_state["last_assessment"]
        assert mild_assess["triage"].level == "SELF_CARE"
        assert len(mild_assess["extraction"].negated_terms) >= 2

        # Exercise live USSD keypad + SMS gateway right inside Streamlit state
        for key_label in ("1", "2", "1", "2"):
            btn = [b for b in at.button if b.label == key_label][0]
            btn.click().run()
            assert not at.exception
        assert at.session_state["ussd_session"].completed is True
        assert at.session_state["ussd_session"].final_level == "URGENT"

        sms_btn = [b for b in at.button if "Send SMS" in b.label][0]
        sms_btn.click().run()
        assert not at.exception
        assert at.session_state["sms_result"] is not None
        assert len(at.session_state["sms_result"]["reply"]) <= 160

        # Verify untouched duration widget (default 0) preserves NLP-parsed duration ('fever for 4 days' -> CLINIC)
        reset_btn = [b for b in at.button if "Start New Assessment" in b.label][0]
        reset_btn.click().run()
        assert at.session_state["duration_days"] == 0
        at.text_area[0].set_value("fever for 4 days").run()
        run_btn_en = [b for b in at.button if "Run Clinical Triage" in b.label][0]
        run_btn_en.click().run()
        assert not at.exception
        dur_assess = at.session_state["last_assessment"]
        assert dur_assess["duration_days"] == 4
        assert dur_assess["triage"].level == "CLINIC"
        assert any(rf.code == "prolonged_fever" for rf in dur_assess["triage"].risk_factors)


def test_deterministic_urgent_banner_rendered_before_optional_llm_call():
    with open("app.py", "r", encoding="utf-8") as f:
        src = f.read()
    banner_pos = src.index("render_triage_banner(")
    copilot_pos = src.index("generate_copilot_brief(")
    assert banner_pos < copilot_pos, "Urgent banner must render before optional LLM copilot network call"

