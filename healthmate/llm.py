"""Live Multi-Provider AI Clinical Copilot (Gemini, Groq, OpenRouter, OpenAI, Local Ollama).

Pure `requests` REST implementation — zero heavy SDK dependencies, works seamlessly on
Streamlit Cloud and local machines, with graceful offline fallback and strict clinical
safety guardrails (LLM can NEVER downgrade a deterministic URGENT triage level).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


@dataclass(frozen=True)
class LLMProviderSpec:
    id: str
    label: str
    default_model: str
    models: List[str]
    env_var: str
    free_tier_hint: str
    requires_key: bool = True


LLM_PROVIDERS: Dict[str, LLMProviderSpec] = {
    "gemini": LLMProviderSpec(
        id="gemini",
        label="Google Gemini (Free Tier Available)",
        default_model="gemini-3.5-flash-lite",
        models=[
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
        ],
        env_var="GEMINI_API_KEY",
        free_tier_hint="Get a free API key at aistudio.google.com/apikey",
    ),
    "groq": LLMProviderSpec(
        id="groq",
        label="Groq Cloud (Ultra-Fast Free Tier)",
        default_model="llama-3.3-70b-versatile",
        models=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        env_var="GROQ_API_KEY",
        free_tier_hint="Get a free API key at console.groq.com/keys",
    ),
    "openrouter": LLMProviderSpec(
        id="openrouter",
        label="OpenRouter (Multi-Model / Free Models)",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        models=[
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemini-2.0-flash-exp:free",
            "openai/gpt-4o-mini",
        ],
        env_var="OPENROUTER_API_KEY",
        free_tier_hint="Get a free key at openrouter.ai/keys",
    ),
    "openai": LLMProviderSpec(
        id="openai",
        label="OpenAI",
        default_model="gpt-4o-mini",
        models=["gpt-4o-mini", "gpt-4.1-mini"],
        env_var="OPENAI_API_KEY",
        free_tier_hint="Use your OpenAI API key from platform.openai.com",
    ),
    "ollama": LLMProviderSpec(
        id="ollama",
        label="Local Ollama (100% Offline Clinic Server)",
        default_model="llama3.2",
        models=["llama3.2", "mistral", "meditron", "gemma2"],
        env_var="OLLAMA_HOST",
        free_tier_hint="Runs locally at http://localhost:11434 — zero internet required",
        requires_key=False,
    ),
}


@dataclass
class LLMConfig:
    provider: str  # "none" | "gemini" | "groq" | "openrouter" | "openai" | "ollama"
    api_key: str = ""
    model: str = ""
    base_url: str = ""

    @property
    def is_ready(self) -> bool:
        if self.provider == "none" or self.provider not in LLM_PROVIDERS:
            return False
        spec = LLM_PROVIDERS[self.provider]
        if not spec.requires_key:
            return True
        return bool(self.api_key.strip())


def resolve_api_key(provider: str, user_key: str = "", secrets_obj: Any = None) -> str:
    """Resolve key priority: explicit UI input > Streamlit secrets > environment variable."""
    if user_key and user_key.strip():
        return user_key.strip()
    spec = LLM_PROVIDERS.get(provider)
    if not spec:
        return ""
    if secrets_obj is not None:
        try:
            if spec.env_var in secrets_obj:
                val = str(secrets_obj[spec.env_var]).strip()
                if val:
                    return val
        except Exception:
            pass
    return os.environ.get(spec.env_var, "").strip()


def auto_detect_llm_config(
    secrets_obj: Any = None,
    ollama_host: str = "http://localhost:11434",
) -> LLMConfig:
    """Auto-select best available provider: Cloud (Gemini > Groq > OpenRouter > OpenAI) -> Local Ollama -> Offline."""
    for provider_id in ("gemini", "groq", "openrouter", "openai"):
        key = resolve_api_key(provider_id, secrets_obj=secrets_obj)
        if key:
            spec = LLM_PROVIDERS[provider_id]
            return LLMConfig(provider=provider_id, api_key=key, model=spec.default_model)

    local_models = check_ollama_available(ollama_host)
    if local_models:
        return LLMConfig(provider="ollama", model=local_models[0], base_url=ollama_host)

    return LLMConfig(provider="none")


def invoke_llm_with_fallback(
    config: LLMConfig,
    system_prompt: str,
    messages: List[Dict[str, str]],
    *,
    allow_ollama_fallback: bool = True,
    ollama_host: str = "http://localhost:11434",
) -> tuple[str, str]:
    """Invoke primary LLM provider and seamlessly fall back to Local Ollama if cloud is unreachable.

    Returns `(response_text, active_provider_label)`.
    """
    try:
        out = invoke_llm(config, system_prompt, messages)
        return out, LLM_PROVIDERS[config.provider].label
    except Exception as primary_err:
        if allow_ollama_fallback and config.provider != "ollama":
            local_models = check_ollama_available(ollama_host)
            if local_models:
                fallback_cfg = LLMConfig(
                    provider="ollama",
                    model=local_models[0],
                    base_url=ollama_host,
                )
                out = invoke_llm(fallback_cfg, system_prompt, messages)
                return out, f"Local Ollama Fallback ({local_models[0]})"
        raise primary_err


def check_ollama_available(host: str = "http://localhost:11434", timeout: float = 0.25) -> List[str]:
    """Return list of installed Ollama model names if local Ollama is reachable, else []."""
    try:
        # Prefer 127.0.0.1 over 'localhost' to avoid Windows IPv6 ::1 2-second connect stalls
        fast_host = host.replace("://localhost", "://127.0.0.1").rstrip("/")
        url = fast_host + "/api/tags"
        resp = requests.get(url, timeout=(timeout, timeout * 2))
        if resp.status_code == 200:
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


def _call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    timeout: int = 25,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 700},
    }
    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:240]}")
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned an empty response.")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def _call_openai_compatible(
    endpoint: str,
    api_key: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    extra_headers: Optional[Dict[str, str]] = None,
    timeout: int = 15,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    full_messages = [{"role": "system", "content": system_prompt}] + messages
    payload = {
        "model": model,
        "messages": full_messages,
        "temperature": 0.25,
        "max_tokens": 700,
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"LLM API error ({resp.status_code}): {resp.text[:240]}")
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError("LLM returned no choices.")
    return str(choices[0]["message"]["content"]).strip()


def _call_ollama(
    host: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    timeout: int = 20,
) -> str:
    url = host.rstrip("/") + "/api/chat"
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    payload = {"model": model, "messages": full_messages, "stream": False}
    resp = requests.post(url, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama error ({resp.status_code}): {resp.text[:240]}")
    data = resp.json()
    return str(data.get("message", {}).get("content", "")).strip()


def invoke_llm(
    config: LLMConfig,
    system_prompt: str,
    messages: List[Dict[str, str]],
) -> str:
    """Dispatch a guardrailed prompt to the selected LLM provider."""
    if not config.is_ready:
        raise ValueError("LLM provider is not configured.")

    spec = LLM_PROVIDERS[config.provider]
    model = config.model or spec.default_model

    if config.provider == "gemini":
        return _call_gemini(config.api_key, model, system_prompt, messages)
    if config.provider == "groq":
        return _call_openai_compatible(
            "https://api.groq.com/openai/v1/chat/completions",
            config.api_key,
            model,
            system_prompt,
            messages,
        )
    if config.provider == "openrouter":
        return _call_openai_compatible(
            "https://openrouter.ai/api/v1/chat/completions",
            config.api_key,
            model,
            system_prompt,
            messages,
            extra_headers={
                "HTTP-Referer": "https://healthmate-ai-demo.streamlit.app",
                "X-Title": "HealthMate AI Triage",
            },
        )
    if config.provider == "openai":
        return _call_openai_compatible(
            "https://api.openai.com/v1/chat/completions",
            config.api_key,
            model,
            system_prompt,
            messages,
        )
    if config.provider == "ollama":
        host = config.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        return _call_ollama(host, model, system_prompt, messages)

    raise ValueError(f"Unsupported provider: {config.provider}")


def build_clinical_system_prompt(language: str, triage_level: str) -> str:
    """Strict safety-first clinical copilot system prompt."""
    return (
        "You are HealthMate AI's Clinical Communication Copilot assisting patients and "
        "Village Health Team (VHT) workers in low-resource East African settings (Uganda).\n\n"
        "STRICT CLINICAL SAFETY RULES:\n"
        f"1. The deterministic safety triage engine has assigned urgency level: {triage_level}. "
        "NEVER downgrade an URGENT triage level or tell an URGENT patient to wait at home.\n"
        "2. NEVER give a definitive medical diagnosis; always frame ML predictions as statistical possibilities "
        "requiring clinician confirmation and bedside tests (e.g., Malaria RDT, blood pressure, urinalysis).\n"
        "3. NEVER prescribe specific antibiotics, injections, or prescription drug dosages. You may mention "
        "standard WHO supportive care such as Oral Rehydration Salts (ORS), clean hydration, rest, and prompt care-seeking.\n"
        "4. Be warm, concise, clear, and easy to understand at a primary-care reading level.\n"
        f"5. Respond primarily in {language}. If responding in Luganda, Swahili, or Runyankole/Rukiga, "
        "use natural, respectful everyday phrasing (you may keep medical terms like 'Malaria RDT' or 'ORS' clear)."
    )


def generate_copilot_brief(
    config: LLMConfig,
    *,
    language: str,
    case_context: Dict[str, Any],
) -> str:
    """Generate a personalized, localized clinical explanation + next steps via live LLM."""
    triage_level = case_context["triage_level"]
    system_prompt = build_clinical_system_prompt(language, triage_level)

    ml_top = case_context.get("ml_predictions", [])[:3]
    ml_str = (
        ", ".join(f"{m['condition']} ({m['probability']*100:.0f}%)" for m in ml_top)
        if ml_top
        else "Insufficient structured features matched"
    )
    user_prompt = (
        f"Patient Profile: Age {case_context['age']}, {case_context['sex']}, "
        f"Pregnant: {case_context['pregnant']}, Region: {case_context.get('region', 'Uganda')}\n"
        f"Reported Symptoms: {case_context['symptom_text']}\n"
        f"Extracted Clinical Indicators: {', '.join(case_context.get('matched_features', [])) or 'None'}\n"
        f"Explicitly Denied/Negated: {', '.join(case_context.get('negated_terms', [])) or 'None'}\n"
        f"Deterministic Triage Decision: {triage_level} (Acuity {case_context['acuity_score']}/100)\n"
        f"Triggered Clinical Reasons: {'; '.join(case_context.get('reasons', []))}\n"
        f"Top ML Statistical Signals: {ml_str}\n\n"
        "Provide a concise, well-structured response with 3 short sections:\n"
        "1. **Plain-Language Assessment** (2-3 calm sentences explaining what stands out and why this triage level was chosen)\n"
        "2. **Safe Immediate Actions** (3 practical bullets tailored to low-resource care)\n"
        "3. **Key Questions to Tell the Clinician** (3 concise questions/details to prepare for the health worker)"
    )
    text, _provider_used = invoke_llm_with_fallback(
        config, system_prompt, [{"role": "user", "content": user_prompt}]
    )
    return text


def chat_clinical_followup(
    config: LLMConfig,
    *,
    language: str,
    case_context: Dict[str, Any],
    chat_history: List[Dict[str, str]],
    user_question: str,
) -> str:
    """Answer follow-up patient/VHT questions grounded strictly in the current triage case."""
    system_prompt = (
        build_clinical_system_prompt(language, case_context["triage_level"])
        + "\n\nCURRENT CASE CONTEXT:\n"
        + case_context.get("sbar_summary", "")
    )
    messages = list(chat_history[-6:]) + [{"role": "user", "content": user_question}]
    text, _provider_used = invoke_llm_with_fallback(config, system_prompt, messages)
    return text
