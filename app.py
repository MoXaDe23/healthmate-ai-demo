"""HealthMate AI v2.0 — Safety-First Multilingual Clinical Triage & Decision Support Platform."""

from __future__ import annotations

import datetime as dt
import html
import json
from typing import Any, Dict, List

import joblib
import pandas as pd
import sklearn
import streamlit as st

from healthmate import __version__
from healthmate.i18n import (
    LANGUAGE_BADGES,
    SUPPORTED_LANGUAGES,
    get_text,
)
from healthmate.knowledge_base import (
    EMERGENCY_HOTLINES,
    SYMPTOM_CATEGORIES,
    UGANDA_FACILITIES,
    UGANDA_REGIONS,
    recommend_facilities,
)
from healthmate.llm import (
    LLMConfig,
    LLM_PROVIDERS,
    chat_clinical_followup,
    check_ollama_available,
    generate_copilot_brief,
    resolve_api_key,
)
from healthmate.ml import (
    load_broad_reference_index,
    predict_conditions,
    search_broad_conditions,
    train_and_benchmark,
)
from healthmate.nlp import extract_clinical_signals
from healthmate.triage import triage
from healthmate.ui import (
    UI_THEMES,
    build_acuity_gauge,
    build_benchmark_chart,
    build_probability_chart,
    build_uganda_facility_map,
    clean_html,
    get_custom_css,
    load_svg_data_uri,
    load_svg_favicon_uri,
    render_extraction_pills,
    render_hero_header,
    render_triage_banner,
)
from healthmate.ussd import USSD_SHORTCODE, USSDSession, process_sms_triage


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="HealthMate AI — Clinical Triage",
    page_icon=load_svg_favicon_uri("Logo-Head.svg") or "🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------
# CACHED RESOURCES
# -----------------------------
@st.cache_resource
def load_model_bundle() -> Dict[str, Any]:
    try:
        payload = joblib.load("model.joblib")
        card = payload.get("model_card", {})
        if (
            card
            and "disease_profiles" in payload
            and card.get("sklearn_version") == sklearn.__version__
        ):
            return payload
    except Exception:
        pass
    # Auto-retrain cleanly if artifact is missing or pickled under a different sklearn version
    return train_and_benchmark()


@st.cache_resource
def load_broad_index():
    return load_broad_reference_index()


@st.cache_data(ttl=30, show_spinner=False)
def cached_ollama_models(host: str = "http://localhost:11434") -> List[str]:
    return check_ollama_available(host)


@st.cache_data
def load_branding_uris() -> tuple[str, str]:
    icon_uri = load_svg_data_uri("Logo-Head.svg") or load_svg_data_uri("logo.svg", viewbox="185 270 605 695")
    lockup_uri = load_svg_data_uri("logo.svg", viewbox="75 270 825 1140")
    return icon_uri, lockup_uri


# -----------------------------
# CHECKBOX DEFINITIONS
# -----------------------------
RED_FLAG_KEYS = [
    ("difficulty_breathing", "q_difficulty_breathing"),
    ("chest_pain_now", "q_chest_pain_now"),
    ("confusion", "q_confusion"),
    ("fainting", "q_fainting"),
    ("bleeding", "q_bleeding"),
    ("stiff_neck", "q_stiff_neck"),
]

OTHER_FLAG_KEYS = [
    ("fever_high", "q_fever_high"),
    ("fever_days_3plus", "q_fever_days_3plus"),
    ("severe_headache", "q_severe_headache"),
    ("persistent_vomiting", "q_persistent_vomiting"),
    ("diarrhea_many", "q_diarrhea_many"),
    ("unable_to_drink", "q_unable_to_drink"),
]

ALL_CHECKBOX_KEYS = [k for k, _ in RED_FLAG_KEYS + OTHER_FLAG_KEYS]


# -----------------------------
# SESSION STATE INITIALIZATION & CALLBACKS
# -----------------------------
def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "language": "English",
        "ui_theme": "clinical_teal",
        "lite_mode": False,
        "region": "Entebbe / Wakiso",
        "symptom_text": "",
        "selected_chips": [],
        "age": 28,
        "sex": "Female",
        "pregnant": False,
        "duration_days": 0,
        "include_temp": False,
        "temp_c": 37.2,
        "pain_scale": 2,
        "last_assessment": None,
        "case_history": [],
        "copilot_pending": False,
        "copilot_brief": None,
        "copilot_error": None,
        "copilot_chat": [],
        "ussd_session": USSDSession(),
        "sms_input": "omusujja ogw'amaanyi okumala ennaku nnya, okusesema",
        "sms_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    for ck in ALL_CHECKBOX_KEYS:
        if f"chk_{ck}" not in st.session_state:
            st.session_state[f"chk_{ck}"] = False


def _clear_checkboxes() -> None:
    for ck in ALL_CHECKBOX_KEYS:
        st.session_state[f"chk_{ck}"] = False


def _apply_preset(preset_id: str) -> None:
    _clear_checkboxes()
    st.session_state["last_assessment"] = None
    st.session_state["copilot_pending"] = False
    st.session_state["copilot_brief"] = None
    st.session_state["copilot_error"] = None
    st.session_state["copilot_chat"] = []

    if preset_id == "mild":
        st.session_state["language"] = "English"
        st.session_state["symptom_text"] = (
            "mild headache, continuous sneezing, runny nose, throat irritation, "
            "no fever, no chest pain"
        )
        st.session_state["selected_chips"] = ["runny_nose", "continuous_sneezing"]
        st.session_state["age"] = 24
        st.session_state["sex"] = "Male"
        st.session_state["pregnant"] = False
        st.session_state["duration_days"] = 1
        st.session_state["include_temp"] = True
        st.session_state["temp_c"] = 37.1
        st.session_state["pain_scale"] = 2
    elif preset_id == "malaria_luganda":
        st.session_state["language"] = "Luganda"
        st.session_state["symptom_text"] = (
            "omusujja ogw'amaanyi okumala ennaku nnya, okukankana, okusesema, "
            "okulumwa omutwe, sweating"
        )
        st.session_state["selected_chips"] = ["chills", "sweating", "nausea"]
        st.session_state["age"] = 29
        st.session_state["sex"] = "Male"
        st.session_state["pregnant"] = False
        st.session_state["duration_days"] = 4
        st.session_state["include_temp"] = True
        st.session_state["temp_c"] = 39.2
        st.session_state["pain_scale"] = 6
        st.session_state["chk_fever_high"] = True
        st.session_state["chk_fever_days_3plus"] = True
    elif preset_id == "cardiac":
        st.session_state["language"] = "English"
        st.session_state["symptom_text"] = (
            "Sudden crushing chest tightness, sweating heavily, vomiting, and difficulty breathing"
        )
        st.session_state["selected_chips"] = ["chest_pain", "breathlessness", "sweating"]
        st.session_state["age"] = 58
        st.session_state["sex"] = "Male"
        st.session_state["pregnant"] = False
        st.session_state["duration_days"] = 0
        st.session_state["include_temp"] = False
        st.session_state["pain_scale"] = 9
        st.session_state["chk_chest_pain_now"] = True
        st.session_state["chk_difficulty_breathing"] = True
    elif preset_id == "pediatric":
        st.session_state["language"] = "Swahili"
        st.session_state["symptom_text"] = (
            "Mtoto ana homa kali 39.8 C, kuhara, kutapika, na hawezi kunywa maji"
        )
        st.session_state["selected_chips"] = ["dehydration", "sunken_eyes"]
        st.session_state["age"] = 3
        st.session_state["sex"] = "Female"
        st.session_state["pregnant"] = False
        st.session_state["duration_days"] = 2
        st.session_state["include_temp"] = True
        st.session_state["temp_c"] = 39.8
        st.session_state["pain_scale"] = 7
        st.session_state["chk_fever_high"] = True
        st.session_state["chk_diarrhea_many"] = True
        st.session_state["chk_unable_to_drink"] = True
    elif preset_id == "obstetric":
        st.session_state["language"] = "English"
        st.session_state["symptom_text"] = (
            "Pregnant 32 weeks with severe headache, blurred vision, swollen legs, and upper abdominal pain"
        )
        st.session_state["selected_chips"] = ["blurred_and_distorted_vision", "swollen_legs"]
        st.session_state["age"] = 27
        st.session_state["sex"] = "Female"
        st.session_state["pregnant"] = True
        st.session_state["duration_days"] = 1
        st.session_state["include_temp"] = False
        st.session_state["pain_scale"] = 7
        st.session_state["chk_severe_headache"] = True


def _reset_assessment() -> None:
    _clear_checkboxes()
    st.session_state["symptom_text"] = ""
    st.session_state["selected_chips"] = []
    st.session_state["age"] = 28
    st.session_state["sex"] = "Female"
    st.session_state["pregnant"] = False
    st.session_state["duration_days"] = 0
    st.session_state["include_temp"] = False
    st.session_state["temp_c"] = 37.2
    st.session_state["pain_scale"] = 2
    st.session_state["last_assessment"] = None
    st.session_state["copilot_pending"] = False
    st.session_state["copilot_brief"] = None
    st.session_state["copilot_error"] = None
    st.session_state["copilot_chat"] = []


_init_state()
model_bundle = load_model_bundle()
broad_index = load_broad_index()
logo_icon_uri, logo_lockup_uri = load_branding_uris()
feature_columns: List[str] = model_bundle["feature_columns"]


# -----------------------------
# SIDEBAR (SETTINGS, LLM COPILOT & BRANDING)
# -----------------------------
with st.sidebar:
    if logo_lockup_uri:
        st.markdown(
            clean_html(f"""
            <div class="hm-sidebar-logo">
              <img src="{logo_lockup_uri}" alt="HealthMate AI" style="width:138px;max-width:100%;" />
            </div>
            """),
            unsafe_allow_html=True,
        )

    lang_preview = get_text(st.session_state["language"])
    st.markdown(f"### ⚙️ {lang_preview['sidebar_settings']}")
    language = st.selectbox(
        lang_preview["sidebar_language"],
        SUPPORTED_LANGUAGES,
        key="language",
        format_func=lambda l: LANGUAGE_BADGES.get(l, l),
    )
    T = get_text(language)

    ui_theme = st.selectbox(
        "🎨 Visual Theme",
        list(UI_THEMES.keys()),
        key="ui_theme",
        format_func=lambda k: UI_THEMES[k].label,
    )

    region = st.selectbox(T["region_label"], UGANDA_REGIONS, key="region")
    lite_mode = st.toggle(
        T["sidebar_lite"],
        key="lite_mode",
        help=T["sidebar_lite_help"],
    )

    st.divider()
    with st.expander(T["sidebar_llm"], expanded=False):
        provider_options = ["auto", "none"] + list(LLM_PROVIDERS.keys())
        provider_labels = {
            "auto": "✨ Auto Smart Fallback (Gemini/Cloud → Local Ollama → Offline)",
            "none": "Offline Only (ML + Clinical Rules)",
            **{k: v.label for k, v in LLM_PROVIDERS.items()},
        }
        selected_provider = st.selectbox(
            "AI Provider",
            provider_options,
            format_func=lambda p: provider_labels[p],
            key="llm_provider",
        )
        llm_config = LLMConfig(provider="none")
        if selected_provider == "auto":
            # Resolve cloud keys first; only probe local Ollama via 30s cached check
            llm_config = LLMConfig(provider="none")
            for pid in ("gemini", "groq", "openrouter", "openai"):
                k = resolve_api_key(pid, secrets_obj=st.secrets)
                if k:
                    llm_config = LLMConfig(provider=pid, api_key=k, model=LLM_PROVIDERS[pid].default_model)
                    break
            if not llm_config.is_ready:
                local_models = cached_ollama_models()
                if local_models:
                    llm_config = LLMConfig(provider="ollama", model=local_models[0], base_url="http://localhost:11434")
            if llm_config.is_ready:
                st.success(f"Auto-connected: **{LLM_PROVIDERS[llm_config.provider].label}** (`{llm_config.model}`)")
                st.caption("Local Ollama (`localhost:11434`) & Offline ML remain ready as automatic fallbacks.")
            else:
                st.info(
                    "No cloud key or local Ollama detected — running in **Offline Edge Mode**. "
                    "Add `GEMINI_API_KEY` in `.streamlit/secrets.toml` (or pick a provider below) to activate live AI."
                )
        elif selected_provider != "none":
            spec = LLM_PROVIDERS[selected_provider]
            st.caption(f"💡 {spec.free_tier_hint}")

            if selected_provider == "ollama":
                ollama_host = st.text_input("Ollama Host URL", value="http://localhost:11434")
                local_models = cached_ollama_models(ollama_host)
                model_choices = local_models if local_models else spec.models
                chosen_model = st.selectbox("Model", model_choices)
                if local_models:
                    st.success(f"Ollama online ({len(local_models)} local model(s))")
                else:
                    st.info("Start Ollama locally (`ollama serve`) to use 100% offline LLM mode.")
                llm_config = LLMConfig(
                    provider="ollama",
                    model=chosen_model,
                    base_url=ollama_host,
                )
            else:
                chosen_model = st.selectbox("Model", spec.models)
                user_key = st.text_input(
                    f"API Key ({spec.env_var})",
                    type="password",
                    placeholder="Paste key (session-only, never saved)",
                )
                resolved_key = resolve_api_key(selected_provider, user_key, st.secrets)
                llm_config = LLMConfig(
                    provider=selected_provider,
                    api_key=resolved_key,
                    model=chosen_model,
                )
                if llm_config.is_ready:
                    st.success("Connected — Hybrid AI Copilot active! (Local Ollama & Offline Edge remain available.)")
                else:
                    st.info("Enter an API key above (or configure `.streamlit/secrets.toml`) to enable live LLM guidance.")

    st.divider()
    st.markdown(f"#### ⚠️ {T['disclaimer_header']}")
    st.caption(
        "HealthMate AI is a clinical decision-support & triage prototype — "
        "not a diagnostic device. Always consult a qualified healthcare worker."
    )

    if st.session_state["case_history"]:
        st.divider()
        st.markdown(f"#### 🗂️ {T['history_header']} ({len(st.session_state['case_history'])})")
        for item in reversed(st.session_state["case_history"][-5:]):
            badge = {"URGENT": "🔴", "CLINIC": "🟠", "SELF_CARE": "🟢"}.get(item["level"], "⚪")
            st.caption(f"{badge} **{item['time']}** · {item['level']} ({item['acuity']}/100) — {item['snippet']}")

    st.divider()
    st.caption(f"HealthMate AI v{__version__} · Built for Low-Resource Care")


# -----------------------------
# INJECT STYLING & HERO HEADER
# -----------------------------
st.markdown(get_custom_css(theme_id=ui_theme, lite_mode=lite_mode), unsafe_allow_html=True)

mode_badge = T["sidebar_mode_hybrid"] if llm_config.is_ready else T["sidebar_mode_offline"]
st.markdown(
    render_hero_header(
        logo_icon_uri=logo_icon_uri,
        title=T["brand"],
        subtitle=T["tagline"],
        mode_badge=mode_badge,
        is_hybrid=llm_config.is_ready,
        language_badge=LANGUAGE_BADGES.get(language, language),
        lite_mode=lite_mode,
    ),
    unsafe_allow_html=True,
)


# -----------------------------
# MAIN NAVIGATION TABS
# -----------------------------
tab_triage, tab_facilities, tab_ussd, tab_model = st.tabs([
    T["tab_triage"],
    T["tab_facilities"],
    T["tab_ussd"],
    T["tab_model"],
])


# ==============================================================================
# TAB 1: SYMPTOM TRIAGE & CLINICAL DECISION SUPPORT
# ==============================================================================
with tab_triage:
    # --- Demo Scenario Presets ---
    st.markdown(f"#### 🎯 {T['demo_cases']}")
    st.caption(T["demo_cases_caption"])
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.button(
        "🟢 Mild Cold",
        width="stretch",
        on_click=_apply_preset,
        args=("mild",),
        help="Mild cold with negated fever & chest pain (tests NegEx negation)",
    )
    p2.button(
        "🟠 Luganda Malaria",
        width="stretch",
        on_click=_apply_preset,
        args=("malaria_luganda",),
        help="Luganda free-text fever, chills & vomiting for 4 days",
    )
    p3.button(
        "🔴 Cardiac Urgent",
        width="stretch",
        on_click=_apply_preset,
        args=("cardiac",),
        help="Acute chest tightness, sweating & difficulty breathing",
    )
    p4.button(
        "🔴 Child IMCI",
        width="stretch",
        on_click=_apply_preset,
        args=("pediatric",),
        help="Swahili 3-year-old with high fever 39.8°C, diarrhea & unable to drink",
    )
    p5.button(
        "🔴 Obstetric Alert",
        width="stretch",
        on_click=_apply_preset,
        args=("obstetric",),
        help="Pregnant patient with severe headache, blurred vision & abdominal pain",
    )

    st.markdown("")

    # --- Symptom Intake & Patient Profile ---
    col_left, col_right = st.columns([1.45, 1.0], gap="large")

    with col_left:
        st.markdown(f"#### 📝 {T['intake_title']}")
        symptom_text = st.text_area(
            T["symptoms_label"],
            key="symptom_text",
            height=118,
            placeholder=T["symptoms_placeholder"],
        )

        # Build clean human-readable chip options across categories
        all_chip_options: List[str] = []
        chip_labels: Dict[str, str] = {}
        for cat, feats in SYMPTOM_CATEGORIES.items():
            for feat in feats:
                if feat in feature_columns and feat not in chip_labels:
                    all_chip_options.append(feat)
                    chip_labels[feat] = f"{feat.replace('_', ' ').title()}  [{cat}]"

        selected_chips = st.multiselect(
            T["chip_picker_label"],
            options=all_chip_options,
            key="selected_chips",
            format_func=lambda f: chip_labels.get(f, f.replace("_", " ").title()),
            help=T["chip_picker_help"],
        )

    with col_right:
        st.markdown(f"#### 👤 {T['profile_title']}")
        r1, r2 = st.columns(2)
        age = r1.number_input(T["age"], min_value=0, max_value=120, step=1, key="age")
        sex = r2.selectbox(
            T["sex"],
            ["Female", "Male"],
            key="sex",
            format_func=lambda s: T["sex_female"] if s == "Female" else T["sex_male"],
        )

        r3, r4 = st.columns(2)
        duration_days = r3.number_input(
            T["duration_days"],
            min_value=0,
            max_value=365,
            step=1,
            key="duration_days",
            help="Leave at 0 to automatically detect symptom duration from your text (e.g., 'for 4 days').",
        )
        if sex == "Female":
            pregnant = r4.checkbox(T["pregnant"], key="pregnant")
        else:
            pregnant = False
            r4.markdown("<div style='padding-top:1.9rem;color:#94A3B8;font-size:0.84rem;'>—</div>", unsafe_allow_html=True)

        pain_scale = st.slider(T["pain_scale"], min_value=0, max_value=10, key="pain_scale")
        include_temp = st.checkbox(T["temp_toggle"], key="include_temp")
        temp_c = None
        if include_temp:
            temp_c = st.slider(T["temp_c"], min_value=35.0, max_value=42.0, step=0.1, key="temp_c")

    # --- Clinical Checkboxes ---
    st.markdown("")
    chk_col1, chk_col2 = st.columns(2, gap="large")
    answers: Dict[str, bool] = {}

    with chk_col1:
        st.markdown(f"##### {T['red_flags_header']}")
        for key_name, i18n_key in RED_FLAG_KEYS:
            answers[key_name] = st.checkbox(T[i18n_key], key=f"chk_{key_name}")

    with chk_col2:
        st.markdown(f"##### {T['other_flags_header']}")
        for key_name, i18n_key in OTHER_FLAG_KEYS:
            answers[key_name] = st.checkbox(T[i18n_key], key=f"chk_{key_name}")

    st.markdown("")
    btn_run_col, btn_reset_col = st.columns([3.2, 1.0])
    run_clicked = btn_run_col.button(T["run_btn"], type="primary", width="stretch")
    btn_reset_col.button(
        T["reset_btn"],
        type="secondary",
        width="stretch",
        on_click=_reset_assessment,
    )

    # --- Execute Pipeline on Submit ---
    if run_clicked:
        has_any_input = bool(
            symptom_text.strip()
            or selected_chips
            or any(answers.values())
            or (temp_c is not None and temp_c >= 38.0)
        )
        if not has_any_input:
            st.warning(T["warning_empty"])
        else:
            extraction = extract_clinical_signals(
                symptom_text=symptom_text,
                feature_columns=feature_columns,
                answers=answers,
                selected_chips=selected_chips,
            )
            ml_preds, ml_sufficient = predict_conditions(
                model_bundle,
                extraction.matched_ml_features,
                top_k=5,
            )
            broad_hits = search_broad_conditions(
                broad_index,
                extraction.normalized_text,
                extraction.matched_ml_features,
                top_k=4,
            )
            eff_duration = (
                int(duration_days)
                if int(duration_days) > 0
                else extraction.parsed_duration_days
            )
            triage_res = triage(
                symptom_text=symptom_text,
                age=int(age),
                sex=sex,
                pregnant=bool(pregnant),
                answers=answers,
                language=language,
                region=region,
                duration_days=eff_duration,
                temp_c=temp_c,
                pain_scale=int(pain_scale),
                selected_chips=selected_chips,
                feature_columns=feature_columns,
                ml_predictions=ml_preds if ml_sufficient else None,
                extraction=extraction,
            )

            assessment = {
                "timestamp": dt.datetime.now().strftime("%H:%M:%S"),
                "language": language,
                "region": region,
                "age": int(age),
                "sex": sex,
                "pregnant": bool(pregnant),
                "duration_days": eff_duration,
                "temp_c": temp_c,
                "pain_scale": int(pain_scale),
                "symptom_text": symptom_text,
                "extraction": extraction,
                "ml_predictions": ml_preds,
                "ml_sufficient": ml_sufficient,
                "broad_hits": broad_hits,
                "triage": triage_res,
            }
            st.session_state["last_assessment"] = assessment
            st.session_state["copilot_brief"] = None
            st.session_state["copilot_error"] = None
            st.session_state["copilot_chat"] = []
            # Defer optional LLM call until AFTER deterministic triage & urgent banner render
            st.session_state["copilot_pending"] = bool(llm_config.is_ready)

            snippet = (symptom_text.strip() or ", ".join(selected_chips) or "Clinical check")[:42]
            st.session_state["case_history"].append({
                "time": assessment["timestamp"],
                "level": triage_res.level,
                "acuity": triage_res.acuity_score,
                "snippet": snippet,
            })

    # --- Render Persisted Assessment Results ---
    assessment = st.session_state.get("last_assessment")
    if assessment is not None:
        st.divider()
        res = assessment["triage"]
        extraction = assessment["extraction"]
        ml_preds = assessment["ml_predictions"]
        ml_sufficient = assessment["ml_sufficient"]
        broad_hits = assessment["broad_hits"]

        # 1. Triage Hero Banner + Acuity Gauge
        banner_key = {"URGENT": "urgent_banner", "CLINIC": "clinic_banner", "SELF_CARE": "self_care_banner"}[res.level]
        top_left, top_right = st.columns([2.2, 1.0], gap="medium")
        with top_left:
            st.markdown(
                render_triage_banner(
                    level=res.level,
                    title=res.title,
                    banner_text=T[banner_key],
                    acuity_score=res.acuity_score,
                    ml_escalated=res.ml_escalated,
                ),
                unsafe_allow_html=True,
            )
            if res.level == "URGENT":
                st.error("📞 **Uganda Emergency Dispatch:** Call **999** / **112** or Red Cross Ambulance **0800 211 088** immediately.")
        with top_right:
            if lite_mode:
                st.metric(T["acuity_label"], f"{res.acuity_score} / 100")
                st.progress(min(1.0, res.acuity_score / 100.0))
            else:
                st.plotly_chart(
                    build_acuity_gauge(res.acuity_score, res.level, theme_id=ui_theme),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        # 2. NLP Clinical Extraction Strip (shows Multilingual + Negation + Vitals)
        red_flag_pills = [rf.code.replace("_", " ").title() for rf in res.risk_factors if rf.is_red_flag]
        st.markdown(f"##### 🔎 {T['nlp_header']}")
        st.markdown(
            f'<div class="hm-card">{render_extraction_pills(red_flag_pills, extraction.matched_ml_features, extraction.translated_phrases, extraction.negated_terms, extraction.parsed_duration_days, extraction.parsed_temp_c)}</div>',
            unsafe_allow_html=True,
        )

        # 3. Reasons + Next Steps + Clarifying Questions
        c_why, c_next = st.columns(2, gap="large")
        with c_why:
            st.markdown(f"#### 🧭 {T['why_header']}")
            for rf in res.risk_factors:
                icon = "🚨" if rf.is_red_flag else ("🩺" if rf.category == "MODERATE" else ("🛡️" if rf.category == "ML_SAFETY" else "👤"))
                st.markdown(f"- {icon} {rf.reason} *(+{rf.points} pts)*")
            if not res.risk_factors:
                for r in res.reasons:
                    st.markdown(f"- ✅ {r}")

        with c_next:
            st.markdown(f"#### ✅ {T['next_header']}")
            for a in res.advice:
                st.markdown(f"- {a}")

            if res.clarifying_questions:
                st.markdown(f"##### ❓ {T['questions_header']}")
                for q in res.clarifying_questions:
                    st.markdown(f"- {q}")

        st.divider()

        # 4. Calibrated ML Predictions + Explainability
        st.markdown(f"#### 🧠 {T['ml_header']}")
        st.caption(T["ml_subtitle"])

        if not ml_sufficient or not ml_preds:
            st.info(T["ml_insufficient"])
        else:
            ml_col_chart, ml_col_cards = st.columns([1.15, 1.0], gap="large")
            with ml_col_chart:
                if lite_mode:
                    for p in ml_preds:
                        st.write(f"**{p['condition']}** — {p['probability']*100:.1f}% ({p['category']})")
                        st.progress(min(1.0, p["probability"]))
                else:
                    st.plotly_chart(
                        build_probability_chart(ml_preds, theme_id=ui_theme),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
            with ml_col_cards:
                for p in ml_preds[:3]:
                    urgent_cls = "hm-cond-card hm-cond-card-urgent" if p["urgency_floor"] == "URGENT" else "hm-cond-card"
                    matched_str = ", ".join(s.replace("_", " ") for s in p["matched_symptoms"]) or "Broad pattern overlap"
                    missing_str = ", ".join(s.replace("_", " ") for s in p["missing_hallmarks"][:3]) or "—"
                    precautions_html = "".join(f"<li>{html.escape(pr)}</li>" for pr in p["precautions"][:2])
                    st.markdown(
                        clean_html(f"""
                        <div class="{urgent_cls}">
                          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                            <span class="hm-cond-name">{html.escape(p['condition'])}</span>
                            <span class="hm-cond-prob">{p['probability']*100:.1f}%</span>
                          </div>
                          <div class="hm-cond-meta">
                            {html.escape(p['category'])} · Safety Floor: <b>{html.escape(p['urgency_floor'])}</b>
                          </div>
                          <div class="hm-cond-body">{html.escape(p['summary'])}</div>
                          <div class="hm-cond-match"><b>Matched:</b> {html.escape(matched_str)}</div>
                          <div class="hm-cond-miss"><b>Check for:</b> {html.escape(missing_str)}</div>
                          <ul class="hm-cond-list">{precautions_html}</ul>
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )

        # Secondary 400-condition broad reference
        if broad_hits:
            with st.expander(f"📚 {T['broad_header']} ({len(broad_hits)} related matches)", expanded=False):
                st.caption(T["broad_caption"])
                for h in broad_hits:
                    st.markdown(
                        f"**{h['name']}** *(similarity {h['similarity']:.2f})*  \n"
                        f"• *Typical symptoms:* {h['symptoms'][:220]}  \n"
                        f"• *Reference care notes:* {h['treatments'][:240]}"
                    )
                    st.markdown("---")

        # 5. Live AI Clinical Copilot + Interactive Follow-Up Q&A Chat
        # Runs AFTER deterministic urgent banner, dispatch hotline, triage guidance, and ML cards
        # have already rendered so network/LLM latency NEVER delays emergency instructions.
        st.markdown(f"#### 🤖 {T['copilot_header']}")
        if llm_config.is_ready:
            if st.session_state.get("copilot_pending"):
                st.session_state["copilot_pending"] = False
                case_ctx = {
                    "age": assessment["age"],
                    "sex": assessment["sex"],
                    "pregnant": assessment["pregnant"],
                    "region": assessment["region"],
                    "symptom_text": assessment["symptom_text"],
                    "matched_features": extraction.matched_ml_features,
                    "negated_terms": extraction.negated_terms,
                    "triage_level": res.level,
                    "acuity_score": res.acuity_score,
                    "reasons": res.reasons,
                    "ml_predictions": ml_preds if ml_sufficient else [],
                    "sbar_summary": res.sbar_summary,
                }
                with st.spinner("Generating optional AI Clinical Copilot brief (triage guidance above is already final)..."):
                    try:
                        st.session_state["copilot_brief"] = generate_copilot_brief(
                            llm_config,
                            language=language,
                            case_context=case_ctx,
                        )
                    except Exception as exc:
                        st.session_state["copilot_error"] = str(exc)

            if st.session_state.get("copilot_error"):
                st.warning(
                    f"Could not reach {LLM_PROVIDERS[llm_config.provider].label}: "
                    f"{st.session_state['copilot_error']}. Offline ML + safety triage remains 100% active."
                )
            elif st.session_state.get("copilot_brief"):
                st.markdown(
                    f'<div class="hm-card">{st.session_state["copilot_brief"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                if st.button("✨ Generate AI Copilot Brief for This Case"):
                    case_ctx = {
                        "age": assessment["age"],
                        "sex": assessment["sex"],
                        "pregnant": assessment["pregnant"],
                        "region": assessment["region"],
                        "symptom_text": assessment["symptom_text"],
                        "matched_features": extraction.matched_ml_features,
                        "negated_terms": extraction.negated_terms,
                        "triage_level": res.level,
                        "acuity_score": res.acuity_score,
                        "reasons": res.reasons,
                        "ml_predictions": ml_preds if ml_sufficient else [],
                        "sbar_summary": res.sbar_summary,
                    }
                    with st.spinner("Generating localized clinical brief..."):
                        try:
                            st.session_state["copilot_brief"] = generate_copilot_brief(
                                llm_config, language=language, case_context=case_ctx
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            # Follow-up clinical Q&A
            for msg in st.session_state["copilot_chat"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            followup_q = st.chat_input(
                "Ask a follow-up question about this case (e.g., hydration, red flags, what to tell the nurse)..."
            )
            if followup_q:
                case_ctx = {
                    "triage_level": res.level,
                    "sbar_summary": res.sbar_summary,
                }
                st.session_state["copilot_chat"].append({"role": "user", "content": followup_q})
                with st.spinner("Thinking..."):
                    try:
                        reply = chat_clinical_followup(
                            llm_config,
                            language=language,
                            case_context=case_ctx,
                            chat_history=st.session_state["copilot_chat"][:-1],
                            user_question=followup_q,
                        )
                    except Exception as exc:
                        reply = f"⚠️ Copilot request failed: {exc}"
                st.session_state["copilot_chat"].append({"role": "assistant", "content": reply})
                st.rerun()
        else:
            st.info(
                "💡 **Running in 100% Offline Edge Mode (Zero API Cost).** "
                "Want live conversational guidance in English, Luganda, Swahili, or Runyankole? "
                "Open **🤖 Connect Live AI Copilot** in the left sidebar and plug in a free "
                "**Google Gemini** (`aistudio.google.com/apikey`), **Groq** (`console.groq.com`), "
                "**OpenRouter**, or local **Ollama** server — deterministic red-flag guardrails always stay enforced."
            )

        # 6. Facilities Preview + SBAR Handoff Export + Disclaimers
        st.divider()
        f_col, s_col = st.columns([1.05, 1.0], gap="large")
        with f_col:
            st.markdown(f"#### 🏥 {T['facilities_header']}")
            for fac in res.matched_facilities[:4]:
                st.markdown(
                    clean_html(f"""
                    <div class="hm-fac-card">
                      <span class="hm-fac-tier">{html.escape(fac.tier)} · {html.escape(fac.region)}</span>
                      <div class="hm-fac-name">{html.escape(fac.name)}</div>
                      <div class="hm-fac-meta">Services: {html.escape(', '.join(fac.services))}</div>
                      <div class="hm-fac-phone">📞 {html.escape(fac.phone)}</div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

        with s_col:
            st.markdown(f"#### 📋 {T['export_header']}")
            st.markdown(res.sbar_summary)
            export_json = json.dumps(
                {
                    "version": __version__,
                    "timestamp": assessment["timestamp"],
                    "language": assessment["language"],
                    "region": assessment["region"],
                    "patient": {
                        "age": assessment["age"],
                        "sex": assessment["sex"],
                        "pregnant": assessment["pregnant"],
                        "duration_days": assessment["duration_days"],
                        "temp_c": assessment["temp_c"],
                        "pain_scale": assessment["pain_scale"],
                    },
                    "triage": {
                        "level": res.level,
                        "acuity_score": res.acuity_score,
                        "red_flag_triggered": res.red_flag_triggered,
                        "ml_escalated": res.ml_escalated,
                        "reasons": res.reasons,
                    },
                    "nlp": {
                        "matched_ml_features": extraction.matched_ml_features,
                        "negated_terms": extraction.negated_terms,
                        "translated_phrases": extraction.translated_phrases,
                    },
                    "ml_top_signals": [
                        {"condition": p["condition"], "probability": round(p["probability"], 4)}
                        for p in ml_preds[:5]
                    ] if ml_sufficient else [],
                },
                indent=2,
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                T["download_md"],
                data=res.sbar_summary,
                file_name=f"healthmate_handoff_{assessment['timestamp'].replace(':', '')}.md",
                mime="text/markdown",
                width="stretch",
            )
            dl2.download_button(
                T["download_json"],
                data=export_json,
                file_name=f"healthmate_case_{assessment['timestamp'].replace(':', '')}.json",
                mime="application/json",
                width="stretch",
            )

        st.markdown("---")
        for d in res.disclaimers:
            st.caption(f"🛡️ {d}")


# ==============================================================================
# TAB 2: UGANDA CARE & REFERRAL NETWORK MAP
# ==============================================================================
with tab_facilities:
    st.markdown("### 🏥 Uganda Healthcare Referral Network & Emergency Directory")
    st.caption(
        "HealthMate AI aligns triage urgency with Uganda's tiered referral system: "
        "**VHT / Self-Care → Health Centre III / IV → District Hospital → Regional & National Referral Hospital**."
    )

    flt1, flt2 = st.columns(2)
    map_region = flt1.selectbox("Filter by Region", UGANDA_REGIONS, index=0, key="map_region_filter")
    map_urgency = flt2.selectbox(
        "Filter by Urgency Tier",
        ["ALL", "URGENT", "CLINIC", "SELF_CARE"],
        key="map_urgency_filter",
    )

    if map_urgency == "ALL":
        shown_facs = [f for f in UGANDA_FACILITIES if map_region == "All Regions" or f.region == map_region]
    else:
        shown_facs = recommend_facilities(map_urgency, region=map_region)

    if not lite_mode and shown_facs:
        st.plotly_chart(
            build_uganda_facility_map(shown_facs, theme_id=ui_theme),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.markdown(f"#### 📞 {T['hotlines_header']}")
    hcols = st.columns(len(EMERGENCY_HOTLINES))
    for col, hl in zip(hcols, EMERGENCY_HOTLINES):
        col.markdown(
            clean_html(f"""
            <div class="hm-fac-card" style="text-align:center;">
              <div class="hm-fac-meta" style="font-weight:600;">{html.escape(hl['name'])}</div>
              <div style="font-size:1.15rem;color:#EF4444;font-weight:800;margin:4px 0;">{html.escape(hl['number'])}</div>
              <div class="hm-fac-meta">{html.escape(hl['note'])}</div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    st.markdown("#### 🗺️ Directory Listings")
    grid_cols = st.columns(2)
    for idx, fac in enumerate(shown_facs):
        with grid_cols[idx % 2]:
            st.markdown(
                clean_html(f"""
                <div class="hm-fac-card">
                  <span class="hm-fac-tier">{html.escape(fac.tier)} · {html.escape(fac.region)}</span>
                  <div class="hm-fac-name">{html.escape(fac.name)}</div>
                  <div class="hm-fac-meta">{html.escape(' · '.join(fac.services))}</div>
                  <div class="hm-fac-phone">📞 {html.escape(fac.phone)} &nbsp;|&nbsp; Tiers: {html.escape(', '.join(fac.urgency_levels))}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )


# ==============================================================================
# TAB 3: LIVE FEATURE-PHONE USSD (*284*911#) & SMS SIMULATOR
# ==============================================================================
with tab_ussd:
    st.markdown("### 📱 Feature-Phone USSD (`*284*911#`) & 2G SMS Triage Simulator")
    st.caption(
        "Designed for rural communities without smartphones or mobile data. Both simulators execute "
        "HealthMate AI's **exact same live clinical triage & multilingual engine** inside single-segment ≤160-character GSM payloads."
    )

    u_col1, u_col2 = st.columns([1.05, 1.15], gap="large")

    with u_col1:
        st.markdown("#### 📟 Interactive USSD Session (`*284*911#`)")
        sess: USSDSession = st.session_state["ussd_session"]
        screen_text = sess.render_screen()
        byte_len = len(screen_text.encode("utf-8"))

        st.markdown(
            clean_html(f"""
            <div class="hm-phone-bezel">
              <div class="hm-phone-brand">HEALTHMATE 2G · {USSD_SHORTCODE}</div>
              <div class="hm-phone-lcd">
                <div class="hm-phone-status">
                  <span>📶 GSM 2G</span>
                  <span>{len(screen_text)}/160 ch · {byte_len}B</span>
                </div>
                {html.escape(screen_text)}
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )
        st.markdown("")

        # Keypad buttons
        k1, k2, k3 = st.columns(3)
        if k1.button("1", key="ussd_1", width="stretch"):
            sess.handle_input("1")
            st.rerun()
        if k2.button("2", key="ussd_2", width="stretch"):
            sess.handle_input("2")
            st.rerun()
        if k3.button("3", key="ussd_3", width="stretch"):
            sess.handle_input("3")
            st.rerun()

        k4, k5, k6 = st.columns(3)
        if k4.button("4", key="ussd_4", width="stretch"):
            sess.handle_input("4")
            st.rerun()
        if k5.button("5", key="ussd_5", width="stretch"):
            sess.handle_input("5")
            st.rerun()
        if k6.button("6", key="ussd_6", width="stretch"):
            sess.handle_input("6")
            st.rerun()

        kb, kr = st.columns(2)
        if kb.button("0 · Back", key="ussd_0", width="stretch"):
            sess.handle_input("0")
            st.rerun()
        if kr.button("🔄 Redial *284*911#", key="ussd_reset", width="stretch"):
            sess.reset()
            st.rerun()

        if sess.history:
            st.caption("Session trace: " + " → ".join(sess.history))

    with u_col2:
        st.markdown("#### ✉️ Live Inbound Multilingual SMS Triage")
        st.caption("Test sending a plain SMS in English, Luganda, Swahili, or Runyankole to short code `84911`.")

        sms_lang = st.selectbox("Reply SMS Language", SUPPORTED_LANGUAGES, key="sms_reply_lang")
        s1, s2 = st.columns(2)
        sms_age = s1.number_input("Patient Age", min_value=0, max_value=120, value=28, key="sms_age")
        sms_preg = s2.checkbox("Pregnant?", value=False, key="sms_preg")
        sms_text = st.text_input(
            "Inbound SMS Message",
            key="sms_input",
            placeholder="e.g. omusujja ogw'amaanyi, okuziyira",
        )

        if st.button("📨 Send SMS to HealthMate Gateway", type="primary", width="stretch"):
            reply, lvl, acuity, nbytes = process_sms_triage(
                sms_text=sms_text,
                age=int(sms_age),
                pregnant=bool(sms_preg),
                language=sms_lang,
            )
            st.session_state["sms_result"] = {
                "inbound": sms_text,
                "reply": reply,
                "level": lvl,
                "acuity": acuity,
                "bytes": nbytes,
            }

        if st.session_state.get("sms_result"):
            sr = st.session_state["sms_result"]
            st.markdown(
                clean_html(f"""
                <div class="hm-card">
                  <div class="hm-fac-meta" style="font-weight:700;">INBOUND SMS → 84911</div>
                  <div class="hm-sms-in">{html.escape(sr['inbound'])}</div>
                  <div class="hm-fac-phone" style="font-weight:700;">
                    OUTBOUND HEALTHMATE SMS ({len(sr['reply'])}/160 chars · {sr['bytes']} bytes · 1 GSM segment)
                  </div>
                  <div class="hm-sms-out">{html.escape(sr['reply'])}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )


# ==============================================================================
# TAB 4: ML MODEL CARD, ZERO-LEAKAGE BENCHMARKS & TRANSPARENCY
# ==============================================================================
with tab_model:
    card = model_bundle["model_card"]
    audit = card["train_audit"]
    leak = card.get("leakage_audit", {})
    benchmarks = card["benchmarks"]

    st.markdown("### 🧠 ML Model Card & Honest Zero-Leakage Benchmarks")
    st.caption(
        "Unlike naive splits that leak duplicated Kaggle rows (including 41/42 exact overlaps between "
        "`Training.csv` and `Testing.csv`), HealthMate AI globally deduplicates all profiles and builds "
        "a **provably 0-overlap disjoint held-out test split** plus **40%–60% missing-symptom stress tests**."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Raw → Unique Profiles",
        f"{audit['raw_rows']:,} → {leak.get('combined_unique_profiles', audit['unique_rows'])}",
    )
    m2.metric(
        "Disjoint Dev / Test Split",
        f"{leak.get('disjoint_dev_rows', 0)} / {leak.get('disjoint_test_rows', 0)}",
        delta=f"Overlap: {leak.get('disjoint_overlap_verified', 0)} (excluded {leak.get('testing_csv_exact_overlap', 0)}/{leak.get('raw_testing_rows', 42)} CSV dupes)",
    )
    m3.metric("Compressed Artifact", f"{card.get('artifact_size_kb', 0)} KB", delta="-94% vs v1 (21.6 MB)")
    ens_row = next((b for b in benchmarks if "Ensemble" in b["model"]), benchmarks[-1])
    m4.metric(
        "60% Missing-Symptom Top-3",
        f"{ens_row['cv5_partial60_top3'] * 100:.1f}%",
        delta=f"Top-1: {ens_row['cv5_partial60_top1'] * 100:.1f}%",
    )

    st.markdown(
        f"**Production Model:** `{card['production_model']}`  \n"
        f"**Training Strategy:** {card['training_strategy']}  \n"
        f"**Runtime:** `scikit-learn {card['sklearn_version']}` · Features / Classes: `{audit['clean_features']} / {audit['unique_classes']}`"
    )

    if not lite_mode:
        st.plotly_chart(
            build_benchmark_chart(benchmarks, theme_id=ui_theme),
            width="stretch",
            config={"displayModeBar": False},
        )

    bench_df = pd.DataFrame(benchmarks).rename(columns={
        "model": "Model",
        "augmented_training": "In-Fold Dropout Aug",
        "cv_folds": "CV Folds",
        "cv5_top1": "CV Top-1",
        "cv5_top3": "CV Top-3",
        "cv5_macro_f1": "CV Macro-F1",
        "cv5_partial40_top1": "40% Missing Top-1",
        "cv5_partial60_top1": "60% Missing Top-1",
        "cv5_partial60_top3": "60% Missing Top-3",
        "heldout_test_top1": "Disjoint Test Top-1",
        "heldout_test_top3": "Disjoint Test Top-3",
        "heldout_test_logloss": "Disjoint Log-Loss",
        "heldout_partial50_top1": "Disjoint 50% Missing Top-1",
        "heldout_partial50_top3": "Disjoint 50% Missing Top-3",
    })
    st.dataframe(bench_df, width="stretch", hide_index=True)

    with st.expander("📚 Explore Expanded 400-Condition Reference Dataset (Apache-2.0)", expanded=False):
        if broad_index is not None:
            st.caption(
                f"Loaded `{len(broad_index.df)}` medical conditions from `QuyenAnhDE/Diseases_Symptoms` (Apache 2.0) "
                "indexed via TF-IDF bigrams for broad educational context alongside the 41-disease ML ensemble."
            )
            search_q = st.text_input("Search 400 conditions by symptom or keyword", placeholder="e.g., palpitations sweating dizziness")
            if search_q.strip():
                hits = search_broad_conditions(broad_index, search_q, [], top_k=6, min_score=0.05)
                if hits:
                    st.dataframe(pd.DataFrame(hits), width="stretch", hide_index=True)
                else:
                    st.info("No close matches found for that term.")
            else:
                st.dataframe(broad_index.df[["Name", "Symptoms", "Treatments"]].head(15), width="stretch", hide_index=True)
        else:
            st.info("Expanded dataset (`data/Diseases_Symptoms.csv`) not found.")

    st.warning(
        "**Clinical Governance Note:** Public symptom-disease datasets serve as a proof-of-concept "
        "statistical layer only. Deterministic WHO/IMCI safety red-flag rules always take precedence, "
        "and real-world deployment requires local epidemiological data, clinician validation, and MoH regulatory review."
    )
