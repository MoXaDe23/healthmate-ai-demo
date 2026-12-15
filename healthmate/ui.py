"""UI rendering utilities: native SVG logo helpers, 4-theme clinical design system CSS,
Plotly visualizations (light & dark aware, with Lite-Mode fallbacks), and sanitized HTML components.
"""

from __future__ import annotations

import base64
import html
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go

from healthmate.knowledge_base import Facility


@dataclass(frozen=True)
class ThemeSpec:
    id: str
    label: str
    is_dark: bool
    bg: str
    sidebar_bg: str
    card_bg: str
    subtle_bg: str
    ink: str
    muted: str
    border: str
    primary: str
    primary_dark: str
    accent_soft_bg: str
    accent_soft_ink: str
    hero_bg: str
    hero_ink: str
    hero_sub: str
    hero_border: str
    hero_pill_bg: str
    hero_pill_border: str
    hero_pill_ink: str
    hero_pill_hybrid_bg: str
    hero_pill_hybrid_border: str
    hero_pill_hybrid_ink: str
    hero_shadow: str
    hero_accent_left: str
    cond_urgent_bg: str
    grid_color: str


UI_THEMES: Dict[str, ThemeSpec] = {
    "clinical_teal": ThemeSpec(
        id="clinical_teal",
        label="🩺 Clinical Glass & Teal (Default)",
        is_dark=False,
        bg="#F4F8F9",
        sidebar_bg="#FFFFFF",
        card_bg="#FFFFFF",
        subtle_bg="#F8FAFC",
        ink="#0F172A",
        muted="#475569",
        border="#E2E8F0",
        primary="#0E8F8B",
        primary_dark="#075E5B",
        accent_soft_bg="#E6FFFA",
        accent_soft_ink="#0F766E",
        hero_bg="linear-gradient(135deg, #064E4B 0%, #0E8F8B 58%, #14B8A6 100%)",
        hero_ink="#FFFFFF",
        hero_sub="#CCFBF1",
        hero_border="rgba(255, 255, 255, 0.14)",
        hero_pill_bg="rgba(255, 255, 255, 0.16)",
        hero_pill_border="rgba(255, 255, 255, 0.28)",
        hero_pill_ink="#FFFFFF",
        hero_pill_hybrid_bg="rgba(255, 185, 34, 0.24)",
        hero_pill_hybrid_border="rgba(255, 185, 34, 0.65)",
        hero_pill_hybrid_ink="#FEF3C7",
        hero_shadow="0 12px 32px rgba(7, 94, 91, 0.18)",
        hero_accent_left="none",
        cond_urgent_bg="#FEF2F2",
        grid_color="#E2E8F0",
    ),
    "minimalist": ThemeSpec(
        id="minimalist",
        label="🤍 Ultra-Clean Clinical Minimalist",
        is_dark=False,
        bg="#FFFFFF",
        sidebar_bg="#FAFAFB",
        card_bg="#FFFFFF",
        subtle_bg="#F9FAFB",
        ink="#111827",
        muted="#6B7280",
        border="#E5E7EB",
        primary="#0E8F8B",
        primary_dark="#0B7A75",
        accent_soft_bg="#F0FDFA",
        accent_soft_ink="#115E59",
        hero_bg="#FFFFFF",
        hero_ink="#0F172A",
        hero_sub="#475569",
        hero_border="#E2E8F0",
        hero_pill_bg="#F1F5F9",
        hero_pill_border="#CBD5E1",
        hero_pill_ink="#0F172A",
        hero_pill_hybrid_bg="#FEF3C7",
        hero_pill_hybrid_border="#F59E0B",
        hero_pill_hybrid_ink="#92400E",
        hero_shadow="0 2px 12px rgba(15, 23, 42, 0.05)",
        hero_accent_left="5px solid #0E8F8B",
        cond_urgent_bg="#FFF5F5",
        grid_color="#E5E7EB",
    ),
    "east_africa": ThemeSpec(
        id="east_africa",
        label="☀️ Warm East Africa Daylight",
        is_dark=False,
        bg="#FAF8F3",
        sidebar_bg="#FFFDF9",
        card_bg="#FFFFFF",
        subtle_bg="#F7F4EC",
        ink="#1C1917",
        muted="#57534E",
        border="#E7E0D3",
        primary="#0E8F8B",
        primary_dark="#065F5B",
        accent_soft_bg="#FEF3C7",
        accent_soft_ink="#92400E",
        hero_bg="linear-gradient(135deg, #065F5B 0%, #0E8F8B 58%, #E07A3F 100%)",
        hero_ink="#FFFFFF",
        hero_sub="#FEF3C7",
        hero_border="rgba(255, 185, 34, 0.35)",
        hero_pill_bg="rgba(255, 255, 255, 0.18)",
        hero_pill_border="rgba(255, 248, 225, 0.40)",
        hero_pill_ink="#FFFFFF",
        hero_pill_hybrid_bg="rgba(255, 185, 34, 0.32)",
        hero_pill_hybrid_border="#FFB922",
        hero_pill_hybrid_ink="#FFFBEB",
        hero_shadow="0 12px 28px rgba(180, 83, 9, 0.15)",
        hero_accent_left="none",
        cond_urgent_bg="#FFF1F0",
        grid_color="#E7E0D3",
    ),
    "dark_command": ThemeSpec(
        id="dark_command",
        label="🌙 Dark Clinical Command Center",
        is_dark=True,
        bg="#0B1320",
        sidebar_bg="#101B2D",
        card_bg="#162235",
        subtle_bg="#1B2A41",
        ink="#F1F5F9",
        muted="#94A3B8",
        border="#263852",
        primary="#14B8A6",
        primary_dark="#0D9488",
        accent_soft_bg="rgba(20, 184, 166, 0.16)",
        accent_soft_ink="#5EEAD4",
        hero_bg="linear-gradient(135deg, #042F2E 0%, #0B525B 55%, #0F766E 100%)",
        hero_ink="#F8FAFC",
        hero_sub="#99F6E4",
        hero_border="rgba(94, 234, 212, 0.25)",
        hero_pill_bg="rgba(15, 23, 42, 0.38)",
        hero_pill_border="rgba(94, 234, 212, 0.35)",
        hero_pill_ink="#E2E8F0",
        hero_pill_hybrid_bg="rgba(255, 185, 34, 0.22)",
        hero_pill_hybrid_border="rgba(255, 185, 34, 0.7)",
        hero_pill_hybrid_ink="#FDE68A",
        hero_shadow="0 14px 36px rgba(0, 0, 0, 0.45)",
        hero_accent_left="none",
        cond_urgent_bg="rgba(153, 27, 27, 0.28)",
        grid_color="#263852",
    ),
}


def get_theme(theme_id: str) -> ThemeSpec:
    return UI_THEMES.get(theme_id, UI_THEMES["clinical_teal"])


def clean_html(snippet: str) -> str:
    """Strip indentation and blank lines so Streamlit's Markdown parser never renders HTML as code blocks."""
    return "\n".join(line.strip() for line in snippet.splitlines() if line.strip())


def load_svg_data_uri(svg_path: str = "logo.svg", *, viewbox: str | None = None) -> str:
    """Read an SVG file, optionally crop via viewBox, strip full-bleed white rect, return data URI."""
    if not os.path.exists(svg_path):
        return ""
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_text = f.read()

    svg_text = re.sub(
        r"<rect\s+width=['\"]973['\"]\s+height=['\"]1617['\"]\s+fill=['\"]white['\"]\s*/>",
        "",
        svg_text,
        count=1,
    )
    if viewbox:
        svg_text = re.sub(r"viewBox=['\"][^'\"]+['\"]", f"viewBox='{viewbox}'", svg_text, count=1)
        svg_text = re.sub(r"\swidth=['\"][^'\"]+['\"]", "", svg_text, count=1)
        svg_text = re.sub(r"\sheight=['\"][^'\"]+['\"]", "", svg_text, count=1)

    encoded = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def load_svg_favicon_uri(svg_path: str = "Logo-Head.svg") -> str:
    """Build a crisp transparent-background square vector favicon data URI from Logo-Head.svg."""
    if not os.path.exists(svg_path):
        svg_path = "logo.svg"
    if not os.path.exists(svg_path):
        return ""
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_text = f.read()

    # Strip any full-canvas white background rect so exterior stays 100% transparent
    svg_text = re.sub(
        r"<rect\s+width=['\"]973['\"]\s+height=['\"]1617['\"]\s+fill=['\"]white['\"]\s*/>",
        "",
        svg_text,
        count=1,
    )
    # Center the 560x657 head silhouette cleanly inside a square 660x660 transparent viewBox
    svg_text = re.sub(r"viewBox=['\"][^'\"]+['\"]", 'viewBox="154 288 660 660" overflow="hidden"', svg_text, count=1)
    svg_text = re.sub(r"\swidth=['\"][^'\"]+['\"]", ' width="64"', svg_text, count=1)
    svg_text = re.sub(r"\sheight=['\"][^'\"]+['\"]", ' height="64"', svg_text, count=1)

    encoded = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def get_custom_css(theme_id: str = "clinical_teal", lite_mode: bool = False) -> str:
    """Return theme-aware, zoom-consistent CSS for HealthMate AI."""
    th = get_theme(theme_id)
    font_import = (
        ""
        if lite_mode
        else "@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');"
    )
    pulse_anim = (
        ""
        if lite_mode
        else """
        @keyframes hm-pulse {
            0% { box-shadow: 0 0 0 0 rgba(254, 202, 202, 0.75); }
            70% { box-shadow: 0 0 0 11px rgba(254, 202, 202, 0); }
            100% { box-shadow: 0 0 0 0 rgba(254, 202, 202, 0); }
        }
        .hm-pulse-dot {
            animation: hm-pulse 1.8s infinite;
        }
        """
    )
    left_accent_rule = f"border-left: {th.hero_accent_left};" if th.hero_accent_left != "none" else ""

    minimalist_input_overrides = ""
    if th.id == "minimalist":
        minimalist_input_overrides = """
        textarea, input, [data-baseweb="select"] > div, [data-baseweb="base-input"] > div {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
        }
        textarea:focus, input:focus, [data-baseweb="select"] > div:focus-within {
            border-color: #0E8F8B !important;
            background-color: #FFFFFF !important;
        }
        """

    dark_widget_overrides = ""
    if th.is_dark:
        dark_widget_overrides = f"""
        .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2,
        .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, label,
        [data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] span,
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] p {{
            color: {th.ink} !important;
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {th.muted} !important;
        }}
        textarea, input, [data-baseweb="select"] > div, [data-baseweb="base-input"] > div {{
            background-color: {th.subtle_bg} !important;
            color: {th.ink} !important;
            border-color: {th.border} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {th.card_bg} !important;
            border-color: {th.border} !important;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {{
            color: {th.ink} !important;
        }}
        div[data-testid="stButton"] > button[kind="secondary"] {{
            background-color: {th.card_bg} !important;
            color: {th.ink} !important;
            border: 1px solid {th.border} !important;
        }}
        div[data-testid="stButton"] > button[kind="secondary"]:hover {{
            border-color: {th.primary} !important;
            background-color: {th.subtle_bg} !important;
        }}
        div[data-testid="stDownloadButton"] > button {{
            background-color: {th.card_bg} !important;
            color: {th.ink} !important;
            border: 1px solid {th.border} !important;
        }}
        [data-testid="stChatInput"] textarea {{
            background-color: {th.subtle_bg} !important;
            color: {th.ink} !important;
        }}
        """

    css = f"""
    <style>
    {font_import}
    :root {{
        --hm-bg: {th.bg};
        --hm-sidebar: {th.sidebar_bg};
        --hm-card: {th.card_bg};
        --hm-subtle: {th.subtle_bg};
        --hm-ink: {th.ink};
        --hm-muted: {th.muted};
        --hm-border: {th.border};
        --hm-primary: {th.primary};
        --hm-primary-dark: {th.primary_dark};
        --hm-soft-bg: {th.accent_soft_bg};
        --hm-soft-ink: {th.accent_soft_ink};
        --hm-coral: #FF6049;
        --hm-gold: #FFB922;
    }}
    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}
    .stApp, [data-testid="stAppViewContainer"] {{
        background: var(--hm-bg);
        color: var(--hm-ink);
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    [data-testid="stSidebar"] {{
        background: var(--hm-sidebar);
        border-right: 1px solid var(--hm-border);
    }}
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1140px;
    }}
    {minimalist_input_overrides}
    {dark_widget_overrides}
    /* Responsive columns: prevent mid-word breaks & crushed controls at 768-1120px zoom */
    [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
        gap: 0.65rem;
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        min-width: min(170px, 100%);
    }}
    div[data-testid="stButton"] > button {{
        min-height: 44px;
        white-space: normal;
        word-break: normal !important;
        overflow-wrap: break-word;
        line-height: 1.25;
    }}
    @media (max-width: 640px) {{
        .block-container {{
            padding-top: 2.4rem;
        }}
        .hm-hero {{
            padding: 1rem 1.1rem;
        }}
        .hm-hero-left {{
            flex-direction: column;
            align-items: flex-start;
            gap: 0.7rem;
        }}
        .hm-hero-pill {{
            white-space: normal;
        }}
    }}
    /* Hero Header Band — Zoom-consistent responsive flex */
    .hm-hero {{
        background: {th.hero_bg};
        border-radius: 20px;
        padding: clamp(1rem, 2.2vw, 1.55rem) clamp(1.1rem, 2.5vw, 1.85rem);
        color: {th.hero_ink};
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.15rem;
        flex-wrap: wrap;
        box-shadow: {th.hero_shadow};
        border: 1px solid {th.hero_border};
        {left_accent_rule}
        margin-bottom: 1.25rem;
        box-sizing: border-box;
        width: 100%;
    }}
    .hm-hero-left {{
        display: flex;
        align-items: center;
        gap: 1.1rem;
        flex-wrap: wrap;
        min-width: 0;
        flex: 1 1 320px;
    }}
    .hm-hero-copy {{
        min-width: 0;
        flex: 1 1 240px;
    }}
    .hm-logo-tile {{
        background: #FFFFFF;
        border-radius: 16px;
        padding: 8px;
        width: 72px;
        height: 72px;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
        border: 1px solid rgba(15, 23, 42, 0.06);
        flex-shrink: 0;
    }}
    .hm-hero h1 {{
        margin: 0;
        font-size: clamp(1.45rem, 2.4vw, 2rem);
        font-weight: 800;
        letter-spacing: -0.025em;
        color: {th.hero_ink} !important;
        line-height: 1.15;
    }}
    .hm-hero p {{
        margin: 0.3rem 0 0 0;
        color: {th.hero_sub} !important;
        font-size: clamp(0.86rem, 1.15vw, 0.98rem);
        font-weight: 400;
        line-height: 1.4;
    }}
    .hm-badge-row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-top: 0.7rem;
    }}
    .hm-hero-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        background: {th.hero_pill_bg};
        border: 1px solid {th.hero_pill_border};
        color: {th.hero_pill_ink};
        font-size: 0.76rem;
        font-weight: 600;
        line-height: 1.25;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        letter-spacing: 0.01em;
        white-space: nowrap;
        flex-shrink: 0;
        height: auto;
    }}
    .hm-hero-pill-hybrid {{
        background: {th.hero_pill_hybrid_bg};
        border: 1px solid {th.hero_pill_hybrid_border};
        color: {th.hero_pill_hybrid_ink};
    }}
    /* Elevated Cards */
    .hm-card {{
        background: var(--hm-card);
        border: 1px solid var(--hm-border);
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
        color: var(--hm-ink);
    }}
    /* Triage Decision Banners */
    .hm-triage-banner {{
        border-radius: 18px;
        padding: 1.35rem 1.55rem;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
    }}
    .hm-triage-URGENT {{
        background: linear-gradient(135deg, #991B1B 0%, #DC2626 65%, #EF4444 100%);
        border: 1px solid #FCA5A5;
    }}
    .hm-triage-CLINIC {{
        background: linear-gradient(135deg, #92400E 0%, #D97706 70%, #F59E0B 100%);
        border: 1px solid #FDE68A;
    }}
    .hm-triage-SELF_CARE {{
        background: linear-gradient(135deg, #065F46 0%, #059669 70%, #10B981 100%);
        border: 1px solid #A7F3D0;
    }}
    .hm-triage-kicker {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
        color: #FFFFFF !important;
    }}
    .hm-pulse-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #FFFFFF;
        display: inline-block;
    }}
    .hm-triage-banner h2 {{
        margin: 0;
        color: #FFFFFF !important;
        font-size: clamp(1.25rem, 2vw, 1.6rem);
        font-weight: 800;
        letter-spacing: -0.02em;
    }}
    .hm-triage-banner p {{
        margin: 0.45rem 0 0 0;
        color: rgba(255, 255, 255, 0.94) !important;
        font-size: 0.95rem;
    }}
    {pulse_anim}
    /* NLP Symptom Extraction Pills */
    .hm-pill-wrap {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.42rem;
        margin-top: 0.25rem;
    }}
    .hm-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.26rem 0.68rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        line-height: 1.25;
        white-space: nowrap;
    }}
    .hm-pill-red {{
        background: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }}
    .hm-pill-teal {{
        background: #CCFBF1;
        color: #115E59;
        border: 1px solid #99F6E4;
    }}
    .hm-pill-blue {{
        background: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
    }}
    .hm-pill-neg {{
        background: var(--hm-subtle);
        color: var(--hm-muted);
        border: 1px dashed var(--hm-border);
        text-decoration: line-through;
    }}
    /* Condition Cards */
    .hm-cond-card {{
        background: var(--hm-subtle);
        border: 1px solid var(--hm-border);
        border-left: 4px solid var(--hm-primary);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.7rem;
        color: var(--hm-ink);
    }}
    .hm-cond-card-urgent {{
        border-left-color: #DC2626;
        background: {th.cond_urgent_bg};
    }}
    .hm-cond-name {{ font-size: 0.96rem; font-weight: 700; color: var(--hm-ink); }}
    .hm-cond-prob {{ font-weight: 700; color: var(--hm-primary); }}
    .hm-cond-meta {{ font-size: 0.78rem; color: var(--hm-muted); margin: 2px 0 6px 0; }}
    .hm-cond-body {{ font-size: 0.84rem; color: var(--hm-ink); margin-bottom: 6px; }}
    .hm-cond-match {{ font-size: 0.78rem; color: var(--hm-primary); }}
    .hm-cond-miss {{ font-size: 0.78rem; color: var(--hm-muted); }}
    .hm-cond-list {{ margin: 6px 0 0 18px; padding: 0; font-size: 0.80rem; color: var(--hm-muted); }}
    /* Facility & Hotline Cards */
    .hm-fac-card {{
        background: var(--hm-card);
        border: 1px solid var(--hm-border);
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        color: var(--hm-ink);
    }}
    .hm-fac-tier {{
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        background: var(--hm-soft-bg);
        color: var(--hm-soft-ink);
        margin-bottom: 0.35rem;
    }}
    .hm-fac-name {{ font-weight: 700; font-size: 0.97rem; color: var(--hm-ink); }}
    .hm-fac-meta {{ font-size: 0.82rem; color: var(--hm-muted); margin-top: 3px; }}
    .hm-fac-phone {{ font-size: 0.82rem; color: var(--hm-primary); font-weight: 600; margin-top: 4px; }}
    /* SMS Gateway Cards */
    .hm-sms-in {{
        background: var(--hm-subtle);
        color: var(--hm-ink);
        padding: 0.65rem 0.85rem;
        border-radius: 10px;
        margin: 4px 0 12px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        border: 1px solid var(--hm-border);
    }}
    .hm-sms-out {{
        background: var(--hm-soft-bg);
        border: 1px solid var(--hm-primary);
        padding: 0.75rem 0.9rem;
        border-radius: 10px;
        margin-top: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        color: var(--hm-ink);
    }}
    /* Feature Phone USSD Simulator */
    .hm-phone-bezel {{
        background: linear-gradient(160deg, #1E293B 0%, #0F172A 100%);
        border-radius: 28px;
        padding: 1.25rem 1.15rem 1.4rem 1.15rem;
        max-width: 350px;
        margin: 0 auto;
        box-shadow: 0 18px 36px rgba(15, 23, 42, 0.30);
        border: 2px solid #334155;
    }}
    .hm-phone-brand {{
        text-align: center;
        color: #94A3B8;
        font-size: 0.72rem;
        letter-spacing: 0.22em;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }}
    .hm-phone-lcd {{
        background: #C8E6B4;
        color: #102A12;
        border: 4px solid #334155;
        border-radius: 10px;
        padding: 0.9rem 0.85rem;
        min-height: 195px;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.80rem;
        line-height: 1.42;
        white-space: pre-wrap;
        box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.20);
    }}
    .hm-phone-status {{
        display: flex;
        justify-content: space-between;
        font-size: 0.68rem;
        font-weight: 700;
        border-bottom: 1px dashed #4B7A47;
        padding-bottom: 0.3rem;
        margin-bottom: 0.5rem;
    }}
    /* Sidebar Logo Card (always crisp white card so SVG logo pops even in Dark Mode) */
    .hm-sidebar-logo {{
        background: #FFFFFF;
        border: 1px solid var(--hm-border);
        border-radius: 16px;
        padding: 0.65rem 0.5rem;
        text-align: center;
        margin-bottom: 0.75rem;
    }}
    /* Metric & Tab Styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.45rem;
        flex-wrap: wrap;
        background: var(--hm-card);
        padding: 0.35rem;
        border-radius: 14px;
        border: 1px solid var(--hm-border);
    }}
    /* Hide BaseWeb underline highlight (misaligns when tabs wrap; solid pill marks active tab) */
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {{
        display: none !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        color: var(--hm-muted);
    }}
    .stTabs [aria-selected="true"] {{
        background: var(--hm-primary) !important;
        color: #FFFFFF !important;
    }}
    div[data-testid="stButton"] > button[kind="primary"] {{
        background: linear-gradient(90deg, var(--hm-primary-dark), var(--hm-primary));
        border: none;
        border-radius: 12px;
        font-weight: 700;
        color: #FFFFFF !important;
        padding: 0.65rem 1.2rem;
        box-shadow: 0 6px 18px rgba(14, 143, 139, 0.25);
    }}
    div[data-testid="stButton"] > button[kind="primary"]:hover {{
        filter: brightness(0.95);
    }}
    div[data-testid="stButton"] > button[kind="secondary"] {{
        border-radius: 10px;
        border: 1px solid var(--hm-border);
        font-weight: 600;
    }}
    </style>
    """
    return clean_html(css)


def render_hero_header(
    logo_icon_uri: str,
    title: str,
    subtitle: str,
    mode_badge: str,
    is_hybrid: bool,
    language_badge: str,
    lite_mode: bool,
) -> str:
    """Return HTML for the branded HealthMate AI hero header."""
    logo_html = (
        f'<img src="{logo_icon_uri}" alt="HealthMate AI Logo" style="width:56px;height:56px;object-fit:contain;" />'
        if logo_icon_uri
        else '<span style="font-size:2.1rem;">🩺</span>'
    )
    mode_cls = "hm-hero-pill hm-hero-pill-hybrid" if is_hybrid else "hm-hero-pill"
    lite_pill = '<span class="hm-hero-pill">⚡ 2G Lite Mode</span>' if lite_mode else ""

    return clean_html(f"""
    <div class="hm-hero">
      <div class="hm-hero-left">
        <div class="hm-logo-tile">{logo_html}</div>
        <div class="hm-hero-copy">
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
          <div class="hm-badge-row">
            <span class="{mode_cls}">{html.escape(mode_badge)}</span>
            <span class="hm-hero-pill">{html.escape(language_badge)}</span>
            <span class="hm-hero-pill">🛡️ WHO / IMCI Red-Flag Safety</span>
            {lite_pill}
          </div>
        </div>
      </div>
    </div>
    """)


def render_triage_banner(level: str, title: str, banner_text: str, acuity_score: int, ml_escalated: bool) -> str:
    """Return HTML for the high-visibility color-coded clinical triage card."""
    dot_html = '<span class="hm-pulse-dot"></span>' if level == "URGENT" else ""
    esc_tag = " · ML SAFETY ESCALATION" if ml_escalated else ""
    label_map = {
        "URGENT": f"EMERGENCY / URGENT{esc_tag}",
        "CLINIC": f"CLINIC EVALUATION (24–48H){esc_tag}",
        "SELF_CARE": "HOME CARE + MONITORING",
    }
    kicker = label_map.get(level, level)
    return clean_html(f"""
    <div class="hm-triage-banner hm-triage-{html.escape(level)}">
      <div class="hm-triage-kicker">{dot_html} {html.escape(kicker)} · ACUITY {acuity_score}/100</div>
      <h2>{html.escape(title)}</h2>
      <p>{html.escape(banner_text)}</p>
    </div>
    """)


def render_extraction_pills(
    red_flag_labels: List[str],
    matched_features: List[str],
    translated_phrases: List[tuple[str, str]],
    negated_terms: List[str],
    parsed_duration: int | None,
    parsed_temp: float | None,
) -> str:
    """Render visual symptom badges proving multilingual, negation, and vital parsing."""
    pills: List[str] = []
    for rf in red_flag_labels:
        pills.append(f'<span class="hm-pill hm-pill-red">🚨 {html.escape(rf)}</span>')
    for src, tgt in translated_phrases:
        pills.append(
            f'<span class="hm-pill hm-pill-blue">🌍 {html.escape(src)} → {html.escape(tgt)}</span>'
        )
    if parsed_temp is not None:
        pills.append(f'<span class="hm-pill hm-pill-blue">🌡️ {parsed_temp:.1f}°C parsed</span>')
    if parsed_duration is not None:
        pills.append(f'<span class="hm-pill hm-pill-blue">⏱️ {parsed_duration} day(s) parsed</span>')
    for feat in matched_features:
        pills.append(
            f'<span class="hm-pill hm-pill-teal">✓ {html.escape(feat.replace("_", " "))}</span>'
        )
    for neg in negated_terms:
        pills.append(
            f'<span class="hm-pill hm-pill-neg">✗ Denied: {html.escape(neg)}</span>'
        )

    if not pills:
        return '<div class="hm-fac-meta">No specific structured symptom terms detected in free text yet.</div>'
    return f'<div class="hm-pill-wrap">{"".join(pills)}</div>'


def build_acuity_gauge(acuity_score: int, level: str, theme_id: str = "clinical_teal") -> go.Figure:
    """Create a sleek semi-circle Clinical Acuity Index gauge (0-100)."""
    th = get_theme(theme_id)
    bar_color = {"URGENT": "#EF4444", "CLINIC": "#F59E0B", "SELF_CARE": "#10B981"}.get(level, th.primary)
    steps = (
        [
            {"range": [0, 35], "color": "rgba(16, 185, 129, 0.25)"},
            {"range": [35, 72], "color": "rgba(245, 158, 11, 0.25)"},
            {"range": [72, 100], "color": "rgba(239, 68, 68, 0.28)"},
        ]
        if th.is_dark
        else [
            {"range": [0, 35], "color": "#D1FAE5"},
            {"range": [35, 72], "color": "#FEF3C7"},
            {"range": [72, 100], "color": "#FEE2E2"},
        ]
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=acuity_score,
            number={"suffix": "/100", "font": {"size": 30, "color": th.ink, "family": "Plus Jakarta Sans"}},
            title={"text": "Clinical Acuity Index", "font": {"size": 14, "color": th.muted}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": th.muted, "tickfont": {"color": th.muted}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": th.subtle_bg,
                "borderwidth": 0,
                "steps": steps,
                "threshold": {
                    "line": {"color": th.ink, "width": 3},
                    "thickness": 0.78,
                    "value": acuity_score,
                },
            },
        )
    )
    fig.update_layout(
        height=215,
        margin=dict(l=18, r=18, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": th.ink},
    )
    return fig


def build_probability_chart(predictions: List[Dict[str, Any]], theme_id: str = "clinical_teal") -> go.Figure:
    """Build clean horizontal bar chart of Top-K calibrated condition probabilities."""
    th = get_theme(theme_id)
    ordered = list(reversed(predictions))
    names = [p["condition"] for p in ordered]
    probs = [round(p["probability"] * 100.0, 1) for p in ordered]
    colors = [
        "#EF4444" if p["urgency_floor"] == "URGENT" else (th.primary if p["urgency_floor"] == "CLINIC" else "#10B981")
        for p in ordered
    ]
    hover = [
        f"<b>{p['condition']}</b><br>"
        f"Probability: {p['probability']*100:.1f}%<br>"
        f"Category: {p['category']}<br>"
        f"Urgency floor: {p['urgency_floor']}<br>"
        f"Matched hallmarks: {p['matched_count']}/{p['hallmark_total']}"
        for p in ordered
    ]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=names,
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=[f"{v:.1f}%" for v in probs],
            textposition="outside",
            textfont=dict(color=th.ink),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover,
        )
    )
    max_x = max(probs + [25.0])
    fig.update_layout(
        height=max(210, 44 * len(ordered) + 45),
        margin=dict(l=8, r=42, t=12, b=16),
        xaxis=dict(title="Calibrated Signal (%)", range=[0, min(108, max_x * 1.24)], gridcolor=th.grid_color, color=th.ink),
        yaxis=dict(title="", automargin=True, color=th.ink),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": th.ink},
    )
    return fig


def build_uganda_facility_map(facilities: List[Facility], theme_id: str = "clinical_teal") -> go.Figure:
    """Render an interactive geographic map of recommended Uganda healthcare facilities."""
    th = get_theme(theme_id)
    tier_colors = {
        "Emergency / National Referral": "#EF4444",
        "Regional Referral": "#F59E0B",
        "District / Hospital": "#38BDF8" if th.is_dark else "#0284C7",
        "Health Centre III / IV": th.primary,
    }
    df = pd.DataFrame([
        {
            "name": f.name,
            "region": f.region,
            "tier": f.tier,
            "lat": f.lat,
            "lon": f.lon,
            "phone": f.phone,
            "services": ", ".join(f.services),
        }
        for f in facilities
    ])

    fig = go.Figure()
    for tier, grp in df.groupby("tier"):
        fig.add_trace(
            go.Scattergeo(
                lat=grp["lat"],
                lon=grp["lon"],
                mode="markers+text",
                name=str(tier),
                text=grp["name"].str.split("(").str[0].str.strip(),
                textposition="top center",
                textfont=dict(size=10, color=th.ink),
                marker=dict(
                    size=13,
                    color=tier_colors.get(str(tier), th.primary),
                    line=dict(width=2, color="#FFFFFF"),
                ),
                customdata=grp[["region", "services", "phone"]].values,
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Region: %{customdata[0]}<br>"
                    "Services: %{customdata[1]}<br>"
                    "Phone: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    fig.update_geos(
        scope="africa",
        center=dict(lat=0.85, lon=32.45),
        lataxis_range=[-1.7, 4.3],
        lonaxis_range=[29.2, 35.4],
        showland=True,
        landcolor="#1B2A41" if th.is_dark else "#EEF6F5",
        showlakes=True,
        lakecolor="#1E3A5F" if th.is_dark else "#BFDBFE",
        showcountries=True,
        countrycolor="#64748B",
        showrivers=True,
        rivercolor="#3B82F6" if th.is_dark else "#93C5FD",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=8, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(color=th.ink)),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": th.ink},
    )
    return fig


def build_benchmark_chart(benchmarks: List[Dict[str, Any]], theme_id: str = "clinical_teal") -> go.Figure:
    """Grouped bar chart comparing ML models across Full CV and 60% Partial-Symptom Stress Test."""
    th = get_theme(theme_id)
    df = pd.DataFrame(benchmarks)
    fig = go.Figure()
    metrics = [
        ("cv5_top1", "Disjoint CV Top-1 (Full)", "#64748B" if th.is_dark else "#94A3B8"),
        ("cv5_partial60_top1", "60% Missing Symptoms Top-1", th.primary),
        ("cv5_partial60_top3", "60% Missing Symptoms Top-3", "#FFB922"),
    ]
    for col, label, color in metrics:
        fig.add_trace(
            go.Bar(
                name=label,
                x=df["model"],
                y=(df[col] * 100.0).round(1),
                marker_color=color,
                text=(df[col] * 100.0).round(1).astype(str) + "%",
                textposition="outside",
                textfont=dict(color=th.ink),
            )
        )
    fig.update_layout(
        barmode="group",
        height=370,
        yaxis=dict(title="Accuracy / Recall (%)", range=[0, 114], gridcolor=th.grid_color, color=th.ink),
        xaxis=dict(title="", tickangle=-14, color=th.ink),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=th.ink)),
        margin=dict(l=12, r=12, t=30, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": th.ink},
    )
    return fig
