"""Clinical knowledge base: canonical symptom/disease cleaning, condition metadata,
WHO/IMCI urgency floors, and Uganda healthcare referral directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


# Raw CSV column name fixes -> canonical clean feature names
RAW_COLUMN_RENAMES: Dict[str, str] = {
    "spotting_ urination": "spotting_urination",
    "foul_smell_of urine": "foul_smell_of_urine",
    "dischromic _patches": "dischromic_patches",
    "cold_hands_and_feets": "cold_hands_and_feet",
    "swollen_extremeties": "swollen_extremities",
    "scurring": "scarring",
    "diarrhoea": "diarrhea",
}

# Raw Kaggle prognosis label fixes -> clean clinical condition names
RAW_DISEASE_RENAMES: Dict[str, str] = {
    "(vertigo) Paroymsal  Positional Vertigo": "Benign Paroxysmal Positional Vertigo (BPPV)",
    "AIDS": "HIV / AIDS",
    "Acne": "Acne",
    "Alcoholic hepatitis": "Alcoholic Hepatitis",
    "Allergy": "Allergic Rhinitis / Allergy",
    "Arthritis": "Arthritis",
    "Bronchial Asthma": "Bronchial Asthma",
    "Cervical spondylosis": "Cervical Spondylosis",
    "Chicken pox": "Chickenpox (Varicella)",
    "Chronic cholestasis": "Chronic Cholestasis",
    "Common Cold": "Common Cold",
    "Dengue": "Dengue Fever",
    "Diabetes ": "Diabetes",
    "Dimorphic hemmorhoids(piles)": "Hemorrhoids (Piles)",
    "Drug Reaction": "Adverse Drug Reaction",
    "Fungal infection": "Fungal Skin Infection",
    "GERD": "GERD (Acid Reflux)",
    "Gastroenteritis": "Acute Gastroenteritis",
    "Heart attack": "Heart Attack (Acute Coronary Syndrome)",
    "Hepatitis B": "Hepatitis B",
    "Hepatitis C": "Hepatitis C",
    "Hepatitis D": "Hepatitis D",
    "Hepatitis E": "Hepatitis E",
    "Hypertension ": "Hypertension",
    "Hyperthyroidism": "Hyperthyroidism",
    "Hypoglycemia": "Hypoglycemia (Low Blood Sugar)",
    "Hypothyroidism": "Hypothyroidism",
    "Impetigo": "Impetigo",
    "Jaundice": "Jaundice (Hepatic/Biliary)",
    "Malaria": "Malaria",
    "Migraine": "Migraine",
    "Osteoarthristis": "Osteoarthritis",
    "Paralysis (brain hemorrhage)": "Stroke / Brain Hemorrhage",
    "Peptic ulcer diseae": "Peptic Ulcer Disease",
    "Pneumonia": "Pneumonia",
    "Psoriasis": "Psoriasis",
    "Tuberculosis": "Tuberculosis (TB)",
    "Typhoid": "Typhoid Fever",
    "Urinary tract infection": "Urinary Tract Infection (UTI)",
    "Varicose veins": "Varicose Veins",
    "hepatitis A": "Hepatitis A",
}


@dataclass(frozen=True)
class ConditionInfo:
    name: str
    category: str
    urgency_floor: str  # "URGENT" | "CLINIC" | "SELF_CARE"
    summary: str
    precautions: List[str]
    diagnostic_note: str


CONDITION_METADATA: Dict[str, ConditionInfo] = {
    "Heart Attack (Acute Coronary Syndrome)": ConditionInfo(
        name="Heart Attack (Acute Coronary Syndrome)",
        category="Cardiovascular Emergency",
        urgency_floor="URGENT",
        summary="Blocked blood flow to heart muscle — a life-threatening emergency requiring immediate emergency care.",
        precautions=["Call emergency services or go to an emergency hospital immediately.", "Rest calmly; do not walk long distances or exert yourself.", "Do not ignore chest pressure, sweating, or breathlessness."],
        diagnostic_note="Requires urgent ECG and cardiac evaluation.",
    ),
    "Stroke / Brain Hemorrhage": ConditionInfo(
        name="Stroke / Brain Hemorrhage",
        category="Neurological Emergency",
        urgency_floor="URGENT",
        summary="Acute bleeding or blocked blood supply in the brain causing sudden weakness, altered consciousness, or headache.",
        precautions=["Go immediately to a referral hospital emergency unit.", "Note exact time symptoms started.", "Do not give food, water, or oral medicines if drowsy or slurring."],
        diagnostic_note="Time-critical emergency; needs urgent neurologic exam and imaging.",
    ),
    "Hypoglycemia (Low Blood Sugar)": ConditionInfo(
        name="Hypoglycemia (Low Blood Sugar)",
        category="Metabolic Emergency",
        urgency_floor="URGENT",
        summary="Dangerously low blood glucose causing sweating, dizziness, shakiness, palpitations, or slurred speech.",
        precautions=["If fully awake and able to swallow safely, take a fast sugar source (glucose water, sweet juice).", "Seek urgent medical evaluation, especially if taking insulin or diabetes tablets.", "If drowsy or unable to swallow, go to emergency care immediately."],
        diagnostic_note="Confirmed immediately via fingerstick blood glucose test.",
    ),
    "Pneumonia": ConditionInfo(
        name="Pneumonia",
        category="Respiratory Infection",
        urgency_floor="CLINIC",
        summary="Acute lung infection causing fever, productive cough, fast breathing, or chest pain.",
        precautions=["Seek prompt clinical assessment for chest auscultation and pulse oximetry.", "Seek emergency care immediately if breathing becomes fast, labored, or lips look bluish.", "Keep hydrated and finish any clinician-prescribed course."],
        diagnostic_note="Evaluated via clinical chest exam, oxygen saturation, and chest X-ray if available.",
    ),
    "Malaria": ConditionInfo(
        name="Malaria",
        category="Vector-Borne Infection",
        urgency_floor="CLINIC",
        summary="Parasitic infection transmitted by mosquitoes causing fever, chills, sweating, headache, and vomiting.",
        precautions=["Get a Malaria Rapid Diagnostic Test (RDT) or blood smear within 24 hours.", "Seek urgent emergency care if severe drowsiness, convulsions, dark urine, or persistent vomiting occur.", "Sleep under an insecticide-treated bed net and stay hydrated."],
        diagnostic_note="WHO recommends confirmatory Malaria RDT or microscopy before ACT treatment.",
    ),
    "Typhoid Fever": ConditionInfo(
        name="Typhoid Fever",
        category="Bacterial Infection",
        urgency_floor="CLINIC",
        summary="Systemic Salmonella Typhi infection causing sustained fever, abdominal pain, headache, and bowel changes.",
        precautions=["See a clinician within 24–48 hours for proper diagnosis and targeted therapy.", "Drink only boiled or treated water and wash hands thoroughly.", "Escalate urgently for severe abdominal pain, confusion, or bloody stool."],
        diagnostic_note="Requires clinical evaluation and appropriate laboratory testing.",
    ),
    "Dengue Fever": ConditionInfo(
        name="Dengue Fever",
        category="Viral Infection",
        urgency_floor="CLINIC",
        summary="Mosquito-borne viral fever marked by high fever, pain behind the eyes, severe muscle/joint pain, and rash.",
        precautions=["Hydrate aggressively with ORS and clean fluids.", "Avoid aspirin or ibuprofen (NSAIDs) due to bleeding risk; use paracetamol only as directed.", "Go to emergency care immediately for bleeding, persistent vomiting, or severe abdominal pain."],
        diagnostic_note="Requires medical monitoring for warning signs and platelet count if available.",
    ),
    "Tuberculosis (TB)": ConditionInfo(
        name="Tuberculosis (TB)",
        category="Chronic Respiratory Infection",
        urgency_floor="CLINIC",
        summary="Bacterial lung infection presenting with chronic cough (>2 weeks), night sweats, weight loss, or coughing blood.",
        precautions=["Visit a Health Centre III/IV TB clinic for sputum GeneXpert / microscopy testing.", "Cover coughs, ventilate indoor rooms, and wear a mask around vulnerable people.", "Go to urgent care immediately if coughing significant blood or breathless."],
        diagnostic_note="Free TB sputum testing and DOTS treatment are widely available at Uganda HC III/IV & hospitals.",
    ),
    "Bronchial Asthma": ConditionInfo(
        name="Bronchial Asthma",
        category="Respiratory Condition",
        urgency_floor="CLINIC",
        summary="Airway inflammation and narrowing causing breathlessness, cough, and chest tightness.",
        precautions=["Use prescribed reliever inhaler if you have one and sit upright.", "Seek emergency care immediately if unable to speak full sentences or inhaler doesn't relieve symptoms.", "Avoid smoke, dust, and known triggers."],
        diagnostic_note="Clinical diagnosis confirmed via lung exam and peak flow/spirometry.",
    ),
    "Acute Gastroenteritis": ConditionInfo(
        name="Acute Gastroenteritis",
        category="Gastrointestinal",
        urgency_floor="CLINIC",
        summary="Stomach and intestinal inflammation causing vomiting, watery diarrhea, and dehydration risk.",
        precautions=["Start Oral Rehydration Salts (ORS) immediately after each loose stool.", "Continue breastfeeding for infants; take small frequent sips if nauseated.", "Seek urgent care for sunken eyes, inability to drink, blood in stool, or very little urine."],
        diagnostic_note="Clinical hydration assessment is key — especially critical in children under 5.",
    ),
    "Urinary Tract Infection (UTI)": ConditionInfo(
        name="Urinary Tract Infection (UTI)",
        category="Urological",
        urgency_floor="CLINIC",
        summary="Bladder or urinary tract infection causing burning urination, frequent urge, or lower abdominal discomfort.",
        precautions=["Visit a clinic for urinalysis and targeted antibiotic prescription.", "Drink plenty of clean water.", "Escalate sooner if pregnant or if high fever, flank/back pain, or vomiting develop."],
        diagnostic_note="Simple urine dipstick/microscopy at HC III confirms UTI.",
    ),
    "Jaundice (Hepatic/Biliary)": ConditionInfo(
        name="Jaundice (Hepatic/Biliary)",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Yellowing of eyes/skin and dark urine signaling liver inflammation, bile blockage, or severe hemolysis.",
        precautions=["See a clinician within 24–48 hours for liver evaluation and hepatitis/malaria screening.", "Avoid alcohol and unnecessary herbal/over-the-counter medicines.", "Seek urgent care for confusion, severe vomiting, or bleeding."],
        diagnostic_note="Needs blood tests (LFTs, bilirubin, hepatitis panel, malaria RDT).",
    ),
    "Hepatitis A": ConditionInfo(
        name="Hepatitis A",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Viral liver infection spread via contaminated food/water causing fever, nausea, dark urine, and jaundice.",
        precautions=["Seek clinical evaluation, rest, and hydrate well.", "Avoid alcohol and liver-taxing medications; practice strict hand hygiene.", "Seek urgent care for confusion, severe abdominal pain, or bleeding."],
        diagnostic_note="Evaluated with clinical exam and liver function tests.",
    ),
    "Hepatitis B": ConditionInfo(
        name="Hepatitis B",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Viral liver infection transmitted via blood or body fluids causing fatigue, jaundice, and dark urine.",
        precautions=["Visit a health facility for Hepatitis B surface antigen (HBsAg) testing and liver review.", "Avoid alcohol and sharing sharp instruments.", "Escalate urgently for confusion or heavy bleeding."],
        diagnostic_note="Rapid HBsAg blood test available at HC IV and hospitals.",
    ),
    "Hepatitis C": ConditionInfo(
        name="Hepatitis C",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Blood-borne viral liver infection causing fatigue, poor appetite, nausea, and yellowing of eyes.",
        precautions=["Seek clinical liver screening and confirmatory testing.", "Avoid alcohol and unprescribed drugs.", "Follow up for antiviral treatment options."],
        diagnostic_note="Screened via anti-HCV blood test.",
    ),
    "Hepatitis D": ConditionInfo(
        name="Hepatitis D",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Liver co-infection occurring with Hepatitis B that can cause sharper hepatic inflammation.",
        precautions=["Seek hospital/specialist medical assessment promptly.", "Avoid alcohol and monitor for confusion or bleeding.", "Rest and stay hydrated."],
        diagnostic_note="Requires hospital laboratory assessment.",
    ),
    "Hepatitis E": ConditionInfo(
        name="Hepatitis E",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Water-borne viral hepatitis — carries heightened danger during pregnancy.",
        precautions=["Seek prompt clinical assessment (URGENT if pregnant).", "Drink boiled/safe water and avoid alcohol.", "Go to emergency care immediately for confusion, bleeding, or severe vomiting."],
        diagnostic_note="Especially high risk in pregnant women; requires hospital monitoring.",
    ),
    "Alcoholic Hepatitis": ConditionInfo(
        name="Alcoholic Hepatitis",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Severe liver inflammation related to heavy alcohol use causing jaundice, abdominal swelling, and nausea.",
        precautions=["Stop alcohol intake completely and see a clinician promptly.", "Seek emergency care for vomiting blood, black stools, or confusion.", "Maintain gentle nutrition and hydration."],
        diagnostic_note="Requires clinical and liver function assessment.",
    ),
    "Chronic Cholestasis": ConditionInfo(
        name="Chronic Cholestasis",
        category="Hepatobiliary",
        urgency_floor="CLINIC",
        summary="Impaired bile flow causing itching, yellowish eyes/skin, nausea, and dark urine.",
        precautions=["Consult a clinician for liver/biliary imaging and blood work.", "Avoid fatty meals and alcohol.", "Report fever or severe right upper abdominal pain immediately."],
        diagnostic_note="Assessed via LFTs and abdominal ultrasound.",
    ),
    "Diabetes": ConditionInfo(
        name="Diabetes",
        category="Endocrine / Metabolic",
        urgency_floor="CLINIC",
        summary="Elevated blood glucose causing frequent urination, excessive thirst/hunger, weight loss, fatigue, or blurred vision.",
        precautions=["Visit a clinic for fasting/random blood glucose testing.", "Seek urgent emergency care if vomiting, rapid deep breathing, fruity breath, or confusion appear (DKA warning).", "Avoid sugary drinks and monitor hydration."],
        diagnostic_note="Easily screened via clinic glucometer.",
    ),
    "Hypertension": ConditionInfo(
        name="Hypertension",
        category="Cardiovascular",
        urgency_floor="CLINIC",
        summary="High blood pressure — often silent, sometimes associated with headache, dizziness, or chest discomfort.",
        precautions=["Have your blood pressure measured at a clinic or pharmacy.", "Go to emergency care immediately if paired with chest pain, severe sudden headache, vision loss, or one-sided weakness.", "Reduce salt intake and do not stop prescribed BP medicines abruptly."],
        diagnostic_note="Diagnosed via repeated blood pressure readings.",
    ),
    "HIV / AIDS": ConditionInfo(
        name="HIV / AIDS",
        category="Infectious / Immunologic",
        urgency_floor="CLINIC",
        summary="Chronic immune deficiency that may present with persistent fever, weight loss, mouth/throat lesions, or recurrent infections.",
        precautions=["Access free, confidential HIV testing and counseling at any Health Centre III/IV.", "Early antiretroviral therapy (ART) enables a long, healthy life.", "Seek prompt care for persistent fever, cough, or severe weight loss."],
        diagnostic_note="Rapid confidential HIV screening available at all public health facilities.",
    ),
    "Adverse Drug Reaction": ConditionInfo(
        name="Adverse Drug Reaction",
        category="Allergy / Pharmacology",
        urgency_floor="CLINIC",
        summary="Unwanted reaction to a medication causing rash, itching, stomach pain, or burning urination.",
        precautions=["Contact a clinician or pharmacist promptly before taking the next dose of a suspected trigger.", "Go to emergency care immediately for facial/lip swelling, wheezing, breathing difficulty, or blistering skin.", "Bring the medication package to the clinic."],
        diagnostic_note="Clinical medication review is essential.",
    ),
    "Peptic Ulcer Disease": ConditionInfo(
        name="Peptic Ulcer Disease",
        category="Gastrointestinal",
        urgency_floor="CLINIC",
        summary="Sores in the stomach or duodenal lining causing burning upper abdominal pain, indigestion, and nausea.",
        precautions=["See a clinician for H. pylori testing and acid-suppressing therapy.", "Avoid ibuprofen, diclofenac, aspirin, smoking, and alcohol.", "Seek emergency care immediately for vomiting blood, black tarry stools, or sudden severe abdominal pain."],
        diagnostic_note="Evaluated via clinical history and H. pylori stool/antigen test.",
    ),
    "Chickenpox (Varicella)": ConditionInfo(
        name="Chickenpox (Varicella)",
        category="Viral Infection",
        urgency_floor="CLINIC",
        summary="Contagious viral infection causing fever, fatigue, and itchy fluid-filled blisters across the body.",
        precautions=["Isolate from pregnant women, newborns, and immunocompromised people until blisters crust over.", "Keep skin clean, avoid scratching, and use paracetamol (never aspirin in children).", "Seek urgent care for breathing trouble, confusion, or infected sores."],
        diagnostic_note="Usually diagnosed clinically from characteristic vesicular rash.",
    ),
    "Impetigo": ConditionInfo(
        name="Impetigo",
        category="Dermatological Infection",
        urgency_floor="CLINIC",
        summary="Contagious superficial bacterial skin infection causing red sores and honey-colored crusts around nose/mouth.",
        precautions=["Visit a clinic for topical or oral antibiotic treatment.", "Wash gently with clean soap/water and avoid sharing towels.", "Escalate if fever or spreading red swelling develops."],
        diagnostic_note="Clinical dermatologic exam.",
    ),
    "Hyperthyroidism": ConditionInfo(
        name="Hyperthyroidism",
        category="Endocrine",
        urgency_floor="CLINIC",
        summary="Overactive thyroid causing weight loss, fast heartbeat, sweating, irritability, and heat intolerance.",
        precautions=["Schedule a clinic visit for thyroid blood tests (TSH/T4).", "Seek urgent care for racing heart with chest pain, high fever, or extreme agitation.", "Avoid excess caffeine."],
        diagnostic_note="Confirmed via thyroid function blood tests.",
    ),
    "Hypothyroidism": ConditionInfo(
        name="Hypothyroidism",
        category="Endocrine",
        urgency_floor="CLINIC",
        summary="Underactive thyroid causing fatigue, weight gain, cold intolerance, puffiness, and low mood.",
        precautions=["Visit a clinic for thyroid hormone testing (TSH).", "Keep warm and monitor energy levels.", "Do not self-dose iodine or thyroid hormones without lab confirmation."],
        diagnostic_note="Confirmed via serum TSH / free T4.",
    ),
    "Migraine": ConditionInfo(
        name="Migraine",
        category="Neurological",
        urgency_floor="SELF_CARE",
        summary="Recurrent throbbing headache often accompanied by nausea, visual disturbances, and light sensitivity.",
        precautions=["Rest in a dark, quiet room and hydrate.", "Seek urgent emergency care if this is a sudden 'thunderclap' worst-ever headache or accompanied by fever, stiff neck, confusion, or weakness.", "Track triggers and consult a clinician if frequent."],
        diagnostic_note="Clinical diagnosis; always exclude red-flag secondary headaches first.",
    ),
    "Benign Paroxysmal Positional Vertigo (BPPV)": ConditionInfo(
        name="Benign Paroxysmal Positional Vertigo (BPPV)",
        category="ENT / Vestibular",
        urgency_floor="CLINIC",
        summary="Brief spinning dizziness triggered by head position changes, sometimes with nausea or unsteadiness.",
        precautions=["Move slowly when standing up and avoid driving/heights during spinning episodes.", "See a clinician for positional maneuvers (Epley maneuver) and balance exam.", "Seek urgent care if paired with slurred speech, limb weakness, or double vision."],
        diagnostic_note="Clinical Dix-Hallpike assessment differentiates inner-ear vertigo from stroke.",
    ),
    "Cervical Spondylosis": ConditionInfo(
        name="Cervical Spondylosis",
        category="Musculoskeletal",
        urgency_floor="CLINIC",
        summary="Age- or posture-related wear of neck joints causing neck pain, stiffness, and sometimes limb tingling.",
        precautions=["Practice gentle posture support and consult a clinician or physiotherapist.", "Seek urgent care if new arm/leg weakness, numbness, or loss of bowel/bladder control occurs.", "Avoid aggressive neck manipulation."],
        diagnostic_note="Clinical neurologic and spine exam.",
    ),
    "Osteoarthritis": ConditionInfo(
        name="Osteoarthritis",
        category="Musculoskeletal",
        urgency_floor="SELF_CARE",
        summary="Degenerative joint wear causing knee, hip, or neck aching and stiffness with movement.",
        precautions=["Use low-impact movement, warm compresses, and weight support as tolerated.", "Consult a clinic if pain limits walking or if a joint becomes hot, red, and acutely swollen.", "Use pain relievers cautiously if you have stomach ulcers or kidney disease."],
        diagnostic_note="Clinical exam; X-ray if persistent.",
    ),
    "Arthritis": ConditionInfo(
        name="Arthritis",
        category="Musculoskeletal / Inflammatory",
        urgency_floor="CLINIC",
        summary="Joint inflammation causing swelling, stiffness, muscle weakness, and painful walking.",
        precautions=["See a clinician to differentiate inflammatory vs infectious joint causes.", "Seek urgent care if a single joint is hot, severely painful, and accompanied by fever.", "Rest inflamed joints and apply gentle cold/warm compresses."],
        diagnostic_note="Clinical exam and basic inflammatory labs.",
    ),
    "GERD (Acid Reflux)": ConditionInfo(
        name="GERD (Acid Reflux)",
        category="Gastrointestinal",
        urgency_floor="SELF_CARE",
        summary="Stomach acid flowing upward into the esophagus causing heartburn, acidity, chest discomfort, or cough.",
        precautions=["Avoid large late meals, spicy/fatty foods, caffeine, and lying flat right after eating.", "IMPORTANT: Chest pain must ALWAYS be evaluated urgently to rule out cardiac causes first.", "Visit a clinic if symptoms persist >2 weeks or swallowing becomes difficult."],
        diagnostic_note="Clinical assessment after excluding cardiac chest pain.",
    ),
    "Common Cold": ConditionInfo(
        name="Common Cold",
        category="Upper Respiratory Viral",
        urgency_floor="SELF_CARE",
        summary="Mild viral upper respiratory illness causing sneezing, runny nose, sore throat, cough, and mild fever.",
        precautions=["Rest, drink warm fluids, and use saline nasal rinse or steam inhalation.", "Antibiotics do not treat viral colds.", "Visit a clinic if fever lasts ≥3 days, breathing becomes hard, or ear/sinus pain worsens."],
        diagnostic_note="Self-limiting viral illness; typically improves within 5–7 days.",
    ),
    "Allergic Rhinitis / Allergy": ConditionInfo(
        name="Allergic Rhinitis / Allergy",
        category="Allergy / ENT",
        urgency_floor="SELF_CARE",
        summary="Allergic nasal and eye reaction causing continuous sneezing, watery eyes, and nasal irritation.",
        precautions=["Minimize dust, pollen, or smoke exposure.", "Consider pharmacist-advised oral antihistamines.", "Go to emergency care immediately if throat tightness, wheezing, or lip/tongue swelling occurs."],
        diagnostic_note="Clinical history of triggers.",
    ),
    "Fungal Skin Infection": ConditionInfo(
        name="Fungal Skin Infection",
        category="Dermatological",
        urgency_floor="SELF_CARE",
        summary="Superficial fungal infection causing itchy, scaly, or discolored skin patches.",
        precautions=["Keep affected skin clean and dry; avoid sharing clothes or towels.", "Ask a clinician or pharmacist for topical antifungal cream (avoid steroid-only creams).", "Seek clinical care if skin becomes swollen, oozing pus, or painful."],
        diagnostic_note="Usually diagnosed visually at primary clinic.",
    ),
    "Acne": ConditionInfo(
        name="Acne",
        category="Dermatological",
        urgency_floor="SELF_CARE",
        summary="Inflamed skin follicles causing blackheads, pimples, and occasional scarring.",
        precautions=["Wash gently twice daily with mild cleanser; avoid squeezing lesions.", "Consult a clinic if severe, painful, or scarring.", "Use non-comedogenic skin products."],
        diagnostic_note="Clinical skin exam.",
    ),
    "Psoriasis": ConditionInfo(
        name="Psoriasis",
        category="Dermatological / Autoimmune",
        urgency_floor="CLINIC",
        summary="Chronic inflammatory skin condition causing scaly silvery patches, nail changes, and sometimes joint pain.",
        precautions=["Moisturize skin regularly and consult a clinician/dermatologist for safe topical therapy.", "Report joint swelling or severe skin cracking/infection.", "Avoid scratching or harsh irritants."],
        diagnostic_note="Clinical dermatologic evaluation.",
    ),
    "Hemorrhoids (Piles)": ConditionInfo(
        name="Hemorrhoids (Piles)",
        category="Gastrointestinal / Proctology",
        urgency_floor="CLINIC",
        summary="Swollen rectal veins causing anal pain/irritation, constipation discomfort, or bright red blood on stool.",
        precautions=["Increase dietary fiber and water; take warm sitz baths.", "Any rectal bleeding should be evaluated by a clinician to confirm cause.", "Seek urgent care for heavy bleeding, dizziness, or severe anal pain."],
        diagnostic_note="Clinical exam.",
    ),
    "Varicose Veins": ConditionInfo(
        name="Varicose Veins",
        category="Vascular",
        urgency_floor="CLINIC",
        summary="Enlarged leg veins causing leg heaviness, swelling, cramps, and visible calf veins.",
        precautions=["Elevate legs when resting, avoid prolonged standing, and stay gently active.", "Seek urgent care if one calf suddenly becomes hot, swollen, and tender (DVT risk) or if breathlessness develops.", "Discuss compression therapy with a clinician."],
        diagnostic_note="Clinical vascular exam / venous Doppler ultrasound if indicated.",
    ),
}


def clean_disease_name(raw_name: str) -> str:
    """Normalize raw dataset prognosis string to a clean clinical label."""
    if raw_name in RAW_DISEASE_RENAMES:
        return RAW_DISEASE_RENAMES[raw_name]
    stripped = raw_name.strip()
    if stripped in RAW_DISEASE_RENAMES:
        return RAW_DISEASE_RENAMES[stripped]
    return stripped


def clean_column_name(raw_col: str) -> str:
    """Normalize raw CSV feature column name."""
    return RAW_COLUMN_RENAMES.get(raw_col, raw_col.strip().replace(" ", "_"))


def get_condition_info(name: str) -> ConditionInfo:
    """Return structured ConditionInfo with a safe default if not listed."""
    if name in CONDITION_METADATA:
        return CONDITION_METADATA[name]
    return ConditionInfo(
        name=name,
        category="General Clinical",
        urgency_floor="CLINIC",
        summary="General clinical condition identified from symptom patterns; clinician evaluation recommended.",
        precautions=[
            "Share your full symptom history with a qualified clinician.",
            "Stay hydrated and monitor for danger signs.",
        ],
        diagnostic_note="Requires professional clinical assessment.",
    )


# Categorized Symptom Groups for Interactive UI Chip Picker
SYMPTOM_CATEGORIES: Dict[str, List[str]] = {
    "General & Fever": [
        "high_fever", "mild_fever", "chills", "shivering", "sweating", "fatigue",
        "lethargy", "malaise", "weight_loss", "loss_of_appetite", "dehydration",
        "swelled_lymph_nodes", "restlessness", "anxiety",
    ],
    "Respiratory & Chest": [
        "breathlessness", "chest_pain", "cough", "phlegm", "mucoid_sputum",
        "rusty_sputum", "blood_in_sputum", "throat_irritation", "runny_nose",
        "congestion", "continuous_sneezing", "sinus_pressure", "loss_of_smell",
        "fast_heart_rate", "palpitations",
    ],
    "Stomach & GI": [
        "vomiting", "nausea", "diarrhea", "abdominal_pain", "stomach_pain",
        "belly_pain", "acidity", "indigestion", "constipation", "bloody_stool",
        "stomach_bleeding", "sunken_eyes", "swelling_of_stomach", "yellowish_skin",
        "yellowing_of_eyes", "dark_urine",
    ],
    "Head, Brain & Eyes": [
        "headache", "dizziness", "stiff_neck", "altered_sensorium", "slurred_speech",
        "weakness_of_one_body_side", "blurred_and_distorted_vision", "visual_disturbances",
        "pain_behind_the_eyes", "spinning_movements", "loss_of_balance", "unsteadiness",
        "redness_of_eyes", "watering_from_eyes", "coma",
    ],
    "Joints, Muscles & Skin": [
        "joint_pain", "muscle_pain", "back_pain", "neck_pain", "knee_pain",
        "swelling_joints", "muscle_weakness", "painful_walking", "skin_rash",
        "itching", "red_spots_over_body", "blister", "skin_peeling", "bruising",
        "swollen_legs",
    ],
    "Urinary & Metabolic": [
        "burning_micturition", "bladder_discomfort", "foul_smell_of_urine",
        "continuous_feel_of_urine", "polyuria", "excessive_hunger",
        "irregular_sugar_level", "abnormal_menstruation", "spotting_urination",
    ],
}


@dataclass(frozen=True)
class Facility:
    name: str
    region: str
    tier: str  # "Emergency / National Referral" | "Regional Referral" | "District / Hospital" | "Health Centre III / IV"
    services: List[str]
    lat: float
    lon: float
    urgency_levels: List[str]  # which triage levels match best
    phone: str


UGANDA_FACILITIES: List[Facility] = [
    Facility(
        name="Mulago National Referral Hospital (Emergency & Casualty)",
        region="Kampala",
        tier="Emergency / National Referral",
        services=["24/7 Emergency", "ICU & Trauma", "Cardiology", "Neurology", "Internal Medicine"],
        lat=0.3381, lon=32.5761,
        urgency_levels=["URGENT"],
        phone="+256 414 554 001",
    ),
    Facility(
        name="Kawempe National Referral Hospital (Maternal & Newborn)",
        region="Kampala",
        tier="Emergency / National Referral",
        services=["24/7 Obstetric Emergency", "NICU", "Pediatrics", "Maternity"],
        lat=0.3712, lon=32.5567,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 414 567 100",
    ),
    Facility(
        name="Kiruddu National Referral Hospital",
        region="Kampala",
        tier="Emergency / National Referral",
        services=["24/7 Emergency", "Internal Medicine", "Infectious Disease", "Lab"],
        lat=0.2584, lon=32.6085,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 414 532 200",
    ),
    Facility(
        name="Kisenyi Health Centre IV (KCCA)",
        region="Kampala",
        tier="Health Centre III / IV",
        services=["Outpatient Clinic", "Malaria RDT", "TB/HIV Clinic", "Maternity", "Lab"],
        lat=0.3086, lon=32.5701,
        urgency_levels=["CLINIC", "SELF_CARE"],
        phone="0800 100 066",
    ),
    Facility(
        name="Entebbe Regional Referral Hospital (Grade B)",
        region="Entebbe / Wakiso",
        tier="Regional Referral",
        services=["24/7 Emergency", "Maternity", "Pediatrics", "Malaria & Lab", "Surgery"],
        lat=0.0628, lon=32.4735,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 414 320 585",
    ),
    Facility(
        name="Katabi Health Centre III / Military Hospital",
        region="Entebbe / Wakiso",
        tier="Health Centre III / IV",
        services=["Outpatient", "Urgent Triage", "Malaria RDT", "Maternity"],
        lat=0.0789, lon=32.4872,
        urgency_levels=["URGENT", "CLINIC", "SELF_CARE"],
        phone="0800 100 066",
    ),
    Facility(
        name="Emmanuel Medical Centre Entebbe",
        region="Entebbe / Wakiso",
        tier="District / Hospital",
        services=["Outpatient Clinic", "24/7 Urgent Care", "Diagnostics", "Pediatrics"],
        lat=0.0564, lon=32.4631,
        urgency_levels=["CLINIC", "SELF_CARE"],
        phone="+256 414 321 400",
    ),
    Facility(
        name="Wakiso Health Centre IV",
        region="Entebbe / Wakiso",
        tier="Health Centre III / IV",
        services=["Outpatient", "Lab & RDT", "Maternity", "Immunization"],
        lat=0.3991, lon=32.4765,
        urgency_levels=["CLINIC", "SELF_CARE"],
        phone="0800 100 066",
    ),
    Facility(
        name="Jinja Regional Referral Hospital",
        region="Jinja (Eastern)",
        tier="Regional Referral",
        services=["24/7 Emergency", "Pediatrics", "Maternity", "Internal Medicine", "Surgery"],
        lat=0.4316, lon=33.2041,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 434 122 000",
    ),
    Facility(
        name="Walukuba Health Centre IV",
        region="Jinja (Eastern)",
        tier="Health Centre III / IV",
        services=["Outpatient", "Malaria RDT", "Maternity", "Lab"],
        lat=0.4395, lon=33.2268,
        urgency_levels=["CLINIC", "SELF_CARE"],
        phone="0800 100 066",
    ),
    Facility(
        name="Mbarara Regional Referral Hospital",
        region="Mbarara (Western)",
        tier="Regional Referral",
        services=["24/7 Emergency", "Teaching Hospital", "Maternity", "Pediatrics", "Lab"],
        lat=-0.6164, lon=30.6582,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 485 420 007",
    ),
    Facility(
        name="Kakoba Health Centre III",
        region="Mbarara (Western)",
        tier="Health Centre III / IV",
        services=["Outpatient", "Malaria RDT", "Antenatal Care", "Community Follow-up"],
        lat=-0.6081, lon=30.6740,
        urgency_levels=["CLINIC", "SELF_CARE"],
        phone="0800 100 066",
    ),
    Facility(
        name="Gulu Regional Referral Hospital",
        region="Gulu (Northern)",
        tier="Regional Referral",
        services=["24/7 Emergency", "Infectious Disease", "Pediatrics", "Maternity"],
        lat=2.7747, lon=32.2990,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 471 432 061",
    ),
    Facility(
        name="Mbale Regional Referral Hospital",
        region="Mbale (Eastern)",
        tier="Regional Referral",
        services=["24/7 Emergency", "Pediatrics", "Maternity", "Lab & Diagnostics"],
        lat=1.0764, lon=34.1774,
        urgency_levels=["URGENT", "CLINIC"],
        phone="+256 454 433 193",
    ),
]

UGANDA_REGIONS: List[str] = [
    "All Regions",
    "Entebbe / Wakiso",
    "Kampala",
    "Mbarara (Western)",
    "Jinja (Eastern)",
    "Gulu (Northern)",
    "Mbale (Eastern)",
]

EMERGENCY_HOTLINES: List[Dict[str, str]] = [
    {"name": "Uganda Police / Emergency Ambulance", "number": "999 / 112", "note": "24/7 National Emergency"},
    {"name": "Ministry of Health Toll-Free Hotline", "number": "0800 100 066", "note": "Free health advice & outbreak reporting"},
    {"name": "Uganda Red Cross Ambulance Dispatch", "number": "0800 211 088", "note": "Emergency medical transport"},
    {"name": "Maternal & Child Health Call Centre", "number": "0800 203 033", "note": "Pregnancy & pediatric guidance"},
]


def recommend_facilities(urgency_level: str, region: str = "All Regions") -> List[Facility]:
    """Return prioritized facilities matching urgency level and optional region."""
    regional = [
        f for f in UGANDA_FACILITIES
        if region == "All Regions" or f.region == region
    ]
    exact = [f for f in regional if urgency_level in f.urgency_levels]
    if exact:
        return exact
    if regional:
        return regional
    return UGANDA_FACILITIES[:4]
