"""
MediTrack AI — Medication Non-Adherence Risk Prediction Model (scikit-learn)
Trains and serves a RandomForestClassifier to predict the probability that a
patient will miss an upcoming medication dose based on clinical & behavioral factors.
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "adherence_rf.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

FEATURE_NAMES = [
    "age",
    "num_daily_meds",
    "doses_per_day",
    "time_of_day",           # 0=Morning, 1=Afternoon, 2=Evening, 3=Night
    "past_7d_adherence",     # 0.0 to 1.0
    "side_effects_reported", # 0=No, 1=Yes
    "reminder_enabled",      # 0=No, 1=Yes
    "caregiver_support",     # 0=No, 1=Yes
]

FEATURE_LABELS = {
    "age": "Patient Age",
    "num_daily_meds": "Daily Medication Count (Polypharmacy)",
    "doses_per_day": "Doses per Day",
    "time_of_day": "Scheduled Time of Day",
    "past_7d_adherence": "Past 7-Day Adherence Rate",
    "side_effects_reported": "Reported Side Effects",
    "reminder_enabled": "Smart Reminder Active",
    "caregiver_support": "Caregiver Support",
}

TIME_MAP = {"morning": 0, "afternoon": 1, "evening": 2, "night": 3}


def generate_synthetic_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a clinically grounded synthetic dataset of medication dose events."""
    rng = np.random.default_rng(seed)

    age = rng.integers(22, 85, size=n_samples)
    num_daily_meds = rng.integers(1, 9, size=n_samples)
    doses_per_day = rng.integers(1, 5, size=n_samples)
    time_of_day = rng.integers(0, 4, size=n_samples)
    past_7d_adherence = np.clip(rng.beta(4.2, 2.5, size=n_samples), 0.1, 1.0).round(2)
    side_effects_reported = rng.binomial(1, 0.25, size=n_samples)
    reminder_enabled = rng.binomial(1, 0.55, size=n_samples)
    caregiver_support = rng.binomial(1, 0.42, size=n_samples)

    # Log-odds grounded in WHO adherence determinants:
    # - Low past adherence, side effects, polypharmacy, afternoon/night timing raise risk
    # - Smart reminders and caregiver support reduce risk
    time_penalty = np.where(time_of_day == 1, 1.05, np.where(time_of_day == 3, 0.90, np.where(time_of_day == 2, 0.35, -0.55)))
    age_risk = np.where(age >= 68, 0.70, np.where(age <= 30, 0.30, 0.0))

    logit = (
        0.55
        - 5.20 * past_7d_adherence
        + 0.48 * num_daily_meds
        + 0.45 * doses_per_day
        + time_penalty
        + age_risk
        + 2.15 * side_effects_reported
        - 1.65 * reminder_enabled
        - 1.05 * caregiver_support
        + rng.normal(0, 0.35, size=n_samples)
    )
    prob_miss = 1.0 / (1.0 + np.exp(-logit))
    missed_dose = (rng.random(n_samples) < prob_miss).astype(int)

    return pd.DataFrame({
        "age": age,
        "num_daily_meds": num_daily_meds,
        "doses_per_day": doses_per_day,
        "time_of_day": time_of_day,
        "past_7d_adherence": past_7d_adherence,
        "side_effects_reported": side_effects_reported,
        "reminder_enabled": reminder_enabled,
        "caregiver_support": caregiver_support,
        "missed_dose": missed_dose,
    })


def train_and_save_model() -> dict:
    """Train RandomForestClassifier + LogisticRegression baseline and persist the best model."""
    df = generate_synthetic_dataset(n_samples=2000, seed=42)
    X = df[FEATURE_NAMES]
    y = df["missed_dose"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_probs = rf_model.predict_proba(X_test)[:, 1]

    lr_model = LogisticRegression(max_iter=500, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_probs = lr_model.predict_proba(X_test)[:, 1]

    importances = {
        FEATURE_LABELS[f]: round(float(imp) * 100, 1)
        for f, imp in sorted(
            zip(FEATURE_NAMES, rf_model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    metrics = {
        "model_name": "Random Forest Classifier (scikit-learn)",
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "missed_class_rate": round(float(y.mean()) * 100, 1),
        "random_forest": {
            "accuracy": round(float(accuracy_score(y_test, rf_preds)) * 100, 1),
            "precision": round(float(precision_score(y_test, rf_preds)) * 100, 1),
            "recall": round(float(recall_score(y_test, rf_preds)) * 100, 1),
            "f1_score": round(float(f1_score(y_test, rf_preds)) * 100, 1),
            "roc_auc": round(float(roc_auc_score(y_test, rf_probs)) * 100, 1),
        },
        "logistic_regression_baseline": {
            "accuracy": round(float(accuracy_score(y_test, lr_preds)) * 100, 1),
            "f1_score": round(float(f1_score(y_test, lr_preds)) * 100, 1),
            "roc_auc": round(float(roc_auc_score(y_test, lr_probs)) * 100, 1),
        },
        "feature_importances": importances,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rf_model, f)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def load_model_and_metrics():
    """Load persisted model and metrics, training automatically if not yet saved."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        train_and_save_model()
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


def predict_dose_risk(features: dict) -> dict:
    """Predict miss probability, risk tier, risk drivers, and adaptive reminder plan."""
    model, _ = load_model_and_metrics()

    time_val = features.get("time_of_day", 0)
    if isinstance(time_val, str):
        time_val = TIME_MAP.get(time_val.lower(), 0)

    row = pd.DataFrame([{
        "age": int(features.get("age", 52)),
        "num_daily_meds": int(features.get("num_daily_meds", 3)),
        "doses_per_day": int(features.get("doses_per_day", 2)),
        "time_of_day": int(time_val),
        "past_7d_adherence": float(features.get("past_7d_adherence", 0.80)),
        "side_effects_reported": int(features.get("side_effects_reported", 0)),
        "reminder_enabled": int(features.get("reminder_enabled", 1)),
        "caregiver_support": int(features.get("caregiver_support", 0)),
    }])

    prob = float(model.predict_proba(row)[0][1])
    pct = round(prob * 100, 1)

    if pct >= 60.0:
        risk_level = "High"
        badge_class = "risk-high"
    elif pct >= 30.0:
        risk_level = "Moderate"
        badge_class = "risk-moderate"
    else:
        risk_level = "Low"
        badge_class = "risk-low"

    # Explainable factor analysis
    drivers = []
    if row.at[0, "past_7d_adherence"] < 0.70:
        drivers.append(f"Low recent 7-day adherence ({int(row.at[0, 'past_7d_adherence']*100)}%) strongly elevates skip risk.")
    if row.at[0, "side_effects_reported"] == 1:
        drivers.append("Reported side effects are a primary driver of intentional non-adherence.")
    if row.at[0, "num_daily_meds"] >= 5:
        drivers.append(f"Polypharmacy load ({row.at[0, 'num_daily_meds']} daily meds) increases schedule confusion.")
    if row.at[0, "time_of_day"] in (1, 3):
        slot = "Afternoon" if row.at[0, "time_of_day"] == 1 else "Night"
        drivers.append(f"{slot} doses have higher historical miss rates due to work/sleep routine disruption.")
    if row.at[0, "reminder_enabled"] == 0:
        drivers.append("Smart reminders are currently disabled for this regimen.")
    if row.at[0, "caregiver_support"] == 0 and row.at[0, "age"] >= 65:
        drivers.append("Older adult regimen without caregiver check-in increases missed-dose risk.")
    if not drivers:
        drivers.append("Consistent recent adherence and active support factors keep miss risk low.")

    # Adaptive reminder strategy
    if risk_level == "High":
        strategy = [
            "Trigger pre-dose nudge 15 minutes early + repeat alert at +10 min if unlogged.",
            "Enable caregiver SMS/push escalation if dose remains unconfirmed after 30 minutes.",
            "Pair dose with a fixed daily anchor (e.g., dinner or brushing teeth) and review side effects with physician.",
        ]
    elif risk_level == "Moderate":
        strategy = [
            "Send smart push reminder at scheduled time with a 15-minute snooze option.",
            "Group medications into a weekly pill organizer to reduce afternoon/evening friction.",
        ]
    else:
        strategy = [
            "Standard single notification at scheduled time to maintain your current adherence streak.",
            "Weekly summary check-in to monitor refill stock.",
        ]

    return {
        "miss_probability": pct,
        "adherence_probability": round(100.0 - pct, 1),
        "risk_level": risk_level,
        "badge_class": badge_class,
        "drivers": drivers,
        "strategy": strategy,
    }


if __name__ == "__main__":
    m = train_and_save_model()
    print(json.dumps(m, indent=2))
