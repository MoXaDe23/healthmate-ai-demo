"""Interactive *284*911# USSD & 160-character SMS Feature-Phone Triage Engine.

Demonstrates how HealthMate AI's exact same clinical triage & multilingual NLP backend
operates over ultra-low-bandwidth 2G GSM USSD sessions and plain SMS for feature phones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from healthmate.triage import triage


USSD_SHORTCODE = "*284*911#"

USSD_LANGUAGES = {
    "1": "English",
    "2": "Luganda",
    "3": "Swahili",
    "4": "Runyankole/Rukiga",
}

USSD_SYMPTOM_PROMPTS = {
    "1": ("Fever / Malaria / Chills", "high fever chills headache sweating"),
    "2": ("Chest / Breathing / Cough", "cough chest tightness"),
    "3": ("Stomach / Vomiting / Diarrhea", "vomiting diarrhea abdominal pain"),
    "4": ("Severe Headache / Dizziness", "severe headache dizziness"),
    "5": ("Pregnancy / Child Illness", "fever vomiting weakness"),
    "6": ("Skin / Urine / Other", "skin rash itching burning urination"),
}

USSD_DANGER_PROMPTS = {
    "1": ("Difficulty breathing or Chest pain", {"difficulty_breathing": True, "chest_pain_now": True}),
    "2": ("Fainting, Bleeding, or Confusion", {"fainting": True, "bleeding": True, "confusion": True}),
    "3": ("Cannot drink / Very high fever", {"unable_to_drink": True, "fever_high": True}),
    "4": ("None of these danger signs", {}),
}

USSD_PATIENT_GROUPS = {
    "1": ("Child (<=5 yrs)", 3, "Female", False),
    "2": ("Adult (6-64 yrs)", 28, "Male", False),
    "3": ("Older adult (>=65 yrs)", 70, "Male", False),
    "4": ("Pregnant woman", 26, "Female", True),
}


@dataclass
class USSDSession:
    step: int = 0
    language: str = "English"
    symptom_choice: Optional[str] = None
    danger_choice: Optional[str] = None
    group_choice: Optional[str] = None
    history: List[str] = field(default_factory=list)
    completed: bool = False
    final_sms: str = ""
    final_level: str = ""

    def render_screen(self) -> str:
        """Render current USSD screen text (compact GSM-7 friendly)."""
        if self.completed:
            return self.final_sms

        if self.step == 0:
            return (
                "HealthMate AI (*284*911#)\n"
                "Select Language / Olulimi:\n"
                "1. English\n"
                "2. Luganda\n"
                "3. Kiswahili\n"
                "4. Runyankole/Rukiga"
            )
        if self.step == 1:
            return (
                f"[{self.language}] Main problem:\n"
                "1. Fever / Chills\n"
                "2. Chest / Breathing / Cough\n"
                "3. Vomiting / Diarrhea\n"
                "4. Severe Headache\n"
                "5. Pregnancy / Child\n"
                "6. Skin / Urine / Other\n"
                "0. Back"
            )
        if self.step == 2:
            return (
                "Any DANGER sign now?\n"
                "1. Hard breathing / Chest pain\n"
                "2. Fainting / Bleeding / Confused\n"
                "3. Cannot drink / Burning fever\n"
                "4. None of these\n"
                "0. Back"
            )
        if self.step == 3:
            return (
                "Who is the patient?\n"
                "1. Child (under 5 yrs)\n"
                "2. Adult (6-64 yrs)\n"
                "3. Older adult (65+ yrs)\n"
                "4. Pregnant woman\n"
                "0. Back"
            )
        return self.final_sms

    def handle_input(self, key: str) -> str:
        """Advance USSD state machine for a single keypad reply."""
        choice = (key or "").strip()
        if choice == "0" and self.step > 0 and not self.completed:
            self.step -= 1
            return self.render_screen()

        if self.completed:
            self.reset()
            return self.render_screen()

        if self.step == 0 and choice in USSD_LANGUAGES:
            self.language = USSD_LANGUAGES[choice]
            self.history.append(f"Lang: {self.language}")
            self.step = 1
        elif self.step == 1 and choice in USSD_SYMPTOM_PROMPTS:
            self.symptom_choice = choice
            self.history.append(f"Symptom: {USSD_SYMPTOM_PROMPTS[choice][0]}")
            self.step = 2
        elif self.step == 2 and choice in USSD_DANGER_PROMPTS:
            self.danger_choice = choice
            self.history.append(f"Danger: {USSD_DANGER_PROMPTS[choice][0]}")
            self.step = 3
        elif self.step == 3 and choice in USSD_PATIENT_GROUPS:
            self.group_choice = choice
            self._finalize()
        return self.render_screen()

    def _finalize(self) -> None:
        _, sym_text = USSD_SYMPTOM_PROMPTS[self.symptom_choice or "1"]
        _, answers = USSD_DANGER_PROMPTS[self.danger_choice or "4"]
        _, age, sex, pregnant = USSD_PATIENT_GROUPS[self.group_choice or "2"]

        # Avoid falsely triggering chest tightness if user chose option 2 + "None of these danger signs"
        if self.symptom_choice == "2" and self.danger_choice == "4":
            sym_text = "cough"
        if self.symptom_choice == "4" and self.danger_choice == "4":
            sym_text = "headache dizziness"

        res = triage(
            symptom_text=sym_text,
            age=age,
            sex=sex,
            pregnant=pregnant,
            answers=answers,
            language=self.language,
        )
        self.final_level = res.level
        self.final_sms = format_compact_sms(res.level, res.acuity_score, self.language)
        self.completed = True

    def reset(self) -> None:
        self.step = 0
        self.language = "English"
        self.symptom_choice = None
        self.danger_choice = None
        self.group_choice = None
        self.history.clear()
        self.completed = False
        self.final_sms = ""
        self.final_level = ""


def format_compact_sms(level: str, acuity_score: int, language: str = "English") -> str:
    """Format a strict <=160-character single-segment GSM SMS triage response."""
    templates: Dict[str, Dict[str, str]] = {
        "English": {
            "URGENT": f"HEALTHMATE URGENT ({acuity_score}/100): Danger signs found. Go to nearest HC IV/Hospital NOW or call 999/112. Do not wait. Not a diagnosis.",
            "CLINIC": f"HEALTHMATE CLINIC ({acuity_score}/100): Visit HC III/IV within 24-48h for exam/Malaria RDT. Drink ORS/water. Call 999 if worse. Not a diagnosis.",
            "SELF_CARE": f"HEALTHMATE HOME CARE ({acuity_score}/100): Rest, hydrate & monitor 48h. Visit clinic if fever >=3d or danger signs appear. Info: 0800100066.",
        },
        "Luganda": {
            "URGENT": f"HEALTHMATE OBULABE ({acuity_score}/100): Genda mu HC IV/Hospital KATI oba kuba 999/112. Tolinda. Kino si kukebera kwa musawo.",
            "CLINIC": f"HEALTHMATE KILINIKI ({acuity_score}/100): Laba omusawo ku HC III/IV mu ssaawa 24-48 (Malaria RDT). Nywa amazzi/ORS. Kuba 999 bwe byeyongera.",
            "SELF_CARE": f"HEALTHMATE EWAKA ({acuity_score}/100): Wummula, nywa amazzi, weetegeereze ssaawa 48. Genda mu ddwaaliro singa byeyongera. 0800100066.",
        },
        "Swahili": {
            "URGENT": f"HEALTHMATE DHARURA ({acuity_score}/100): Dalili za hatari. Nenda HC IV/Hospitali SASA au piga 999/112. Usisubiri. Si utambuzi wa daktari.",
            "CLINIC": f"HEALTHMATE KLINIKI ({acuity_score}/100): Muone tabibu HC III/IV ndani ya saa 24-48 (kipimo RDT). Kunywa maji/ORS. Piga 999 hali ikizidi.",
            "SELF_CARE": f"HEALTHMATE NYUMBANI ({acuity_score}/100): Pumzika, kunywa maji, fuatilia saa 48. Nenda kliniki dalili zikizidi. Msaada: 0800100066.",
        },
        "Runyankole/Rukiga": {
            "URGENT": f"HEALTHMATE AKABI ({acuity_score}/100): Gyenda aha HC IV/Hospital HATI nari teera 999/112. Otalinda. Tikiri kukebera kw'omushaho.",
            "CLINIC": f"HEALTHMATE KILINIKI ({acuity_score}/100): Reeba omushaho HC III/IV omu shaaha 24-48. Nywa amaizi/ORS. Teera 999 byayongyera.",
            "SELF_CARE": f"HEALTHMATE OMU KA ({acuity_score}/100): Huura, nywa amaizi, oyetegyereze shaaha 48. Gyenda aha kiliniki byayongyera. 0800100066.",
        },
    }
    msg = templates.get(language, templates["English"])[level]
    return msg[:160]


def process_sms_triage(
    sms_text: str,
    age: int = 28,
    pregnant: bool = False,
    language: str = "English",
) -> Tuple[str, str, int, int]:
    """Process a raw inbound SMS message and return `(reply_sms, level, acuity, byte_len)`."""
    res = triage(
        symptom_text=sms_text,
        age=age,
        sex="Female" if pregnant else "Male",
        pregnant=pregnant,
        answers={},
        language=language,
    )
    reply = format_compact_sms(res.level, res.acuity_score, language)
    return reply, res.level, res.acuity_score, len(reply.encode("utf-8"))
