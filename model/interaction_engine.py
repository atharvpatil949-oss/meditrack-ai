"""
MediTrack AI — Drug Interaction Checker & TF-IDF NLP Health Insights Assistant
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SUPPORTED_DRUGS = [
    "Metformin",
    "Amlodipine",
    "Atorvastatin",
    "Losartan",
    "Aspirin",
    "Ibuprofen",
    "Warfarin",
    "Lisinopril",
    "Omeprazole",
    "Levothyroxine",
    "Glimepiride",
    "Clopidogrel",
]

# Pairwise clinically documented drug-drug interactions (normalized alphabetical tuple keys)
INTERACTIONS = {
    ("aspirin", "ibuprofen"): {
        "severity": "Major",
        "summary": "Ibuprofen can block Aspirin's antiplatelet cardioprotective effect and increase gastrointestinal bleeding risk.",
        "action": "Avoid routine co-administration; consult your doctor about alternative pain relief (such as acetaminophen).",
    },
    ("aspirin", "warfarin"): {
        "severity": "Major",
        "summary": "Combined anticoagulant and antiplatelet therapy significantly raises the risk of severe bleeding.",
        "action": "Only take together under strict specialist supervision with regular INR monitoring.",
    },
    ("clopidogrel", "omeprazole"): {
        "severity": "Major",
        "summary": "Omeprazole inhibits CYP2C19 enzyme activation of Clopidogrel, reducing its blood-thinning protection.",
        "action": "Ask your physician about switching Omeprazole to Pantoprazole or an H2 blocker.",
    },
    ("ibuprofen", "lisinopril"): {
        "severity": "Moderate",
        "summary": "NSAIDs like Ibuprofen can blunt the blood-pressure-lowering effect of ACE inhibitors and strain kidney function.",
        "action": "Limit NSAID use, stay well hydrated, and monitor blood pressure closely.",
    },
    ("ibuprofen", "losartan"): {
        "severity": "Moderate",
        "summary": "Ibuprofen may reduce Losartan's antihypertensive effect and increase risk of acute kidney injury.",
        "action": "Discuss safer pain-management options with your prescribing clinician.",
    },
    ("amlodipine", "atorvastatin"): {
        "severity": "Minor",
        "summary": "Generally safe together; Amlodipine may slightly increase Atorvastatin levels at high doses.",
        "action": "Standard combination in cardiovascular care; report any unexplained muscle aches to your doctor.",
    },
    ("glimepiride", "metformin"): {
        "severity": "Minor",
        "summary": "Common therapeutic combination for Type 2 Diabetes, though additive blood-sugar lowering can cause hypoglycemia.",
        "action": "Take with meals as prescribed and monitor fasting blood glucose regularly.",
    },
    ("levothyroxine", "omeprazole"): {
        "severity": "Moderate",
        "summary": "Reduced stomach acid from Omeprazole can lower Levothyroxine absorption.",
        "action": "Take Levothyroxine on an empty stomach at least 30–60 minutes before breakfast and separate from acid reducers.",
    },
    ("ibuprofen", "warfarin"): {
        "severity": "Major",
        "summary": "High risk of serious gastrointestinal and internal bleeding when NSAIDs are combined with Warfarin.",
        "action": "Avoid Ibuprofen completely while on Warfarin unless explicitly cleared by your hematologist.",
    },
}

KNOWLEDGE_BASE = [
    {
        "intent": "missed_dose",
        "patterns": "forgot missed dose late pill what should I do double dose skipped medicine",
        "response": (
            "If you miss a dose, take it as soon as you remember—unless it is already close to your next scheduled dose. "
            "Never double up two doses to catch up, as this can trigger hypoglycemia (for diabetes meds like Metformin) or sudden blood pressure drops. "
            "Log the missed dose in MediTrack AI so your adaptive reminder schedule adjusts automatically."
        ),
    },
    {
        "intent": "side_effects",
        "patterns": "side effect nausea dizziness headache stomach upset muscle pain fatigue cough",
        "response": (
            "Mild side effects (like stomach upset from Metformin) often improve when taken with meals, while persistent dizziness, swelling, or muscle pain warrants a doctor's review. "
            "Never stop chronic-care medications abruptly without medical guidance. Use the Risk Predictor to flag side effects so your care plan highlights them for your next clinic visit."
        ),
    },
    {
        "intent": "food_timing",
        "patterns": "before food after food empty stomach meal timing morning night best time to take",
        "response": (
            "Timing affects absorption and tolerability: Metformin works best with or right after meals to prevent GI upset; "
            "Atorvastatin is often taken in the evening; Levothyroxine requires an empty stomach 30–60 minutes before breakfast; "
            "and Amlodipine can be taken consistently at the same time each day with or without food."
        ),
    },
    {
        "intent": "blood_sugar",
        "patterns": "blood sugar glucose diabetes hba1c fasting high sugar low sugar hypoglycemia metformin",
        "response": (
            "Consistent medication adherence directly improves glycemic control—clinical research shows every 10% gain in adherence lowers HbA1c measurably. "
            "Track your fasting glucose alongside your Metformin doses in the Vitals tab, and seek prompt care if readings drop below 70 mg/dL or stay persistently above 250 mg/dL."
        ),
    },
    {
        "intent": "blood_pressure",
        "patterns": "blood pressure hypertension bp systolic diastolic amlodipine losartan salt",
        "response": (
            "Hypertension is often silent, which is why missed doses frequently go unnoticed until complications arise. "
            "Take your antihypertensive medication at the same anchor time daily, log weekly BP readings in MediTrack AI, and avoid over-the-counter NSAIDs like Ibuprofen without checking interactions."
        ),
    },
    {
        "intent": "refill_planning",
        "patterns": "refill running out stock pharmacy prescription renewal travel pack",
        "response": (
            "Running out of medication is one of the top preventable causes of adherence gaps. "
            "MediTrack AI tracks remaining pill counts and flags refills once stock drops to 7 days or fewer—set a pharmacy pickup reminder a week ahead and carry an extra 3-day supply when traveling."
        ),
    },
    {
        "intent": "caregiver_alerts",
        "patterns": "caregiver family alert elderly parent reminder help compliance streak",
        "response": (
            "Patients managing 4+ medications or aged 65+ benefit significantly from caregiver check-ins. "
            "Enable Caregiver Support in your adherence profile to escalate missed high-priority doses and keep a shared weekly adherence summary."
        ),
    },
]

_vectorizer = TfidfVectorizer(stop_words="english")
_kb_matrix = _vectorizer.fit_transform([item["patterns"] for item in KNOWLEDGE_BASE])


def check_drug_interactions(selected_drugs: list[str]) -> list[dict]:
    """Check all pairs among selected_drugs against the clinical interaction database."""
    cleaned = sorted({d.strip() for d in selected_drugs if d.strip()})
    findings = []
    for i in range(len(cleaned)):
        for j in range(i + 1, len(cleaned)):
            d1, d2 = cleaned[i], cleaned[j]
            key = tuple(sorted([d1.lower(), d2.lower()]))
            if key in INTERACTIONS:
                info = INTERACTIONS[key]
                findings.append({
                    "pair": f"{d1} + {d2}",
                    "severity": info["severity"],
                    "summary": info["summary"],
                    "action": info["action"],
                })
    return findings


def answer_health_query(query: str, active_meds: list[str], adherence_rate: float) -> dict:
    """Match a user's natural-language question using TF-IDF cosine similarity and personalize the insight."""
    if not query or not query.strip():
        return {
            "intent": "general",
            "confidence": 0.0,
            "answer": "Ask me about missed doses, meal timing, side effects, blood pressure/sugar tracking, or refill planning.",
            "disclaimer": "Informational guidance only — always consult a licensed physician before changing prescribed therapy.",
        }

    q_vec = _vectorizer.transform([query])
    sims = cosine_similarity(q_vec, _kb_matrix).flatten()
    best_idx = int(sims.argmax())
    best_score = float(sims[best_idx])

    med_list_str = ", ".join(active_meds[:4]) if active_meds else "your active prescriptions"

    if best_score >= 0.08:
        matched = KNOWLEDGE_BASE[best_idx]
        answer = matched["response"]
        intent = matched["intent"]
    else:
        intent = "personalized_summary"
        answer = (
            f"Based on your current regimen ({med_list_str}) and recent adherence rate of {adherence_rate:.1f}%, "
            "the best step is to pair every dose with a fixed daily habit, keep smart reminders enabled for afternoon/night slots, "
            "and run the Drug Interaction Checker before adding any over-the-counter painkillers or supplements."
        )

    return {
        "intent": intent,
        "confidence": round(min(best_score * 100 * 1.6, 98.0), 1) if best_score >= 0.08 else 65.0,
        "answer": answer,
        "disclaimer": "Educational AI guidance only — not a substitute for professional medical diagnosis or prescription changes.",
    }
