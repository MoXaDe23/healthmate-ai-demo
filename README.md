# HealthMate AI v2.0 🩺

**Safety-first, multilingual clinical symptom triage & decision support for low-resource settings** — combining:
- **WHO / IMCI-inspired deterministic red-flag triage** (hard single-red-flag escalation, maternal & pediatric safeguards, vitals & pain integration, 0–100 Clinical Acuity Index)
- **Negation-aware multilingual clinical NLP** across **English, Luganda, Swahili, and Runyankole/Rukiga** (with NegEx-style negation filtering, duration/temperature parsing, colloquial synonym mapping, and fuzzy typo tolerance)
- **Calibrated Soft-Voting ML Ensemble** (`LogisticRegression + ComplementNB + ExtraTrees`, trained with zero-leakage deduplicated CV and in-fold partial-symptom dropout augmentation) + **400-condition Apache-2.0 TF-IDF broad reference lookup**
- **Optional Live Multi-Provider AI Clinical Copilot** (Google Gemini, Groq, OpenRouter, OpenAI, or 100% offline local Ollama) with strict clinical safety guardrails & interactive follow-up Q&A
- **Interactive `*284*911#` USSD & 2G SMS Feature-Phone Simulator** + **Uganda Referral Network Map** + **Downloadable SBAR Clinical Handoff Reports** + **2G Low-Bandwidth Lite Mode**

> ⚠️ **Medical Disclaimer:** HealthMate AI provides clinical decision support and triage guidance only. It **does not diagnose** and is **not a substitute** for professional medical care.

---

## ✨ What Was Rebuilt in v2.0
- **Critical Safety Fixes:** Any single red flag (difficulty breathing, chest pain, confusion, fainting/seizure, unusual bleeding, stroke/meningitis signs, obstetric or pediatric IMCI danger) now triggers immediate `URGENT` escalation; ML high-acuity urgency floors cross-check triage so contradictions like *"Heart Attack → Self-Care"* can never occur.
- **Authentic Multilingual Triage:** UI, clinical follow-up questions, triage advice, disclaimers, AND free-text symptom extraction work natively in **English, Luganda, Swahili, and Runyankole/Rukiga**.
- **Honest Zero-Leakage ML Pipeline:** Cleans raw dataset typos & duplicate columns (`fluid_overload`), audits and excludes `41/42` overlapping Kaggle `Testing.csv` rows, builds a provably **0-overlap disjoint 80/20 held-out split** (`244` dev / `61` unseen test profiles), achieves **88.9% Top-1 / 98.0% Top-3** under 60% missing symptoms (`100.0%` on the 61-row disjoint test set), and compresses `model.joblib` by **93%** (`21.6 MB → 1.5 MB`).
- **Dual-Dataset Coverage:** Combines the 41-disease supervised ML ensemble with a 400-condition TF-IDF semantic reference (`QuyenAnhDE/Diseases_Symptoms`, Apache 2.0).
- **Modern SVG Branded UI:** Native crisp `logo.svg` integration, Plotly Clinical Acuity Gauge & probability charts, Uganda healthcare facility map, SBAR Markdown/JSON exports, and Low-Bandwidth Lite Mode.

---

## 🧩 Project Structure
```text
healthmate-ai-demo/
├── app.py                        # Modernized multi-tab Streamlit application
├── triage_engine.py              # Backward-compatible facade for healthmate.triage
├── train_model.py                # Zero-leakage ML training & benchmark CLI
├── model.joblib                  # Compressed calibrated ensemble + model card (~1.3 MB)
├── logo.svg                      # Vector brand emblem
├── requirements.txt              # Runtime dependencies
├── runtime.txt                   # Python 3.11 pin for Streamlit Cloud
├── healthmate/
│   ├── i18n.py                   # 4-language UI translations + clinical lexicon
│   ├── knowledge_base.py         # 41-disease metadata, urgency floors & Uganda referral directory
│   ├── nlp.py                    # Negation-aware multilingual symptom, duration & temp extractor
│   ├── triage.py                 # WHO/IMCI safety-first triage engine & SBAR builder
│   ├── ml.py                     # Calibrated ensemble, stress benchmarks & 400-condition TF-IDF
│   ├── llm.py                    # Multi-provider LLM copilot (Gemini/Groq/OpenRouter/OpenAI/Ollama)
│   ├── ussd.py                   # Live *284*911# USSD state machine & <=160-char SMS gateway
│   └── ui.py                     # SVG helpers, CSS design system & Plotly charts
├── data/
│   ├── Training.csv              # Primary 41-disease symptom matrix
│   ├── Testing.csv               # Held-out benchmark split
│   └── Diseases_Symptoms.csv     # Apache-2.0 400-condition expanded reference dataset
└── tests/
    └── test_healthmate.py        # Comprehensive automated pytest suite
```

---

## 🚀 Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-train & benchmark the ML ensemble
python train_model.py

# 3. Run the automated test suite
pytest -v

# 4. Launch the Streamlit web app
streamlit run app.py
```

### Connecting a Live AI Clinical Copilot (Optional)
Open **🤖 Connect Live AI Copilot** in the app sidebar or set any of the following environment variables / Streamlit secrets:
- `GEMINI_API_KEY` (free tier at [aistudio.google.com/apikey](https://aistudio.google.com/apikey))
- `GROQ_API_KEY` (free tier at [console.groq.com](https://console.groq.com))
- `OPENROUTER_API_KEY`
- `OPENAI_API_KEY`
- Local **Ollama** (`http://localhost:11434`) for 100% offline rural clinic deployments
