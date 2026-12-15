# MediTrack AI — Smart Medication Tracker & Health Insights Assistant

**Lenovo | Bharat Cares — Artificial Intelligence Capstone Project**  
**UN Sustainable Development Goal:** SDG 3 — Good Health and Well-Being (Targets 3.4 & 3.8)  
**Author:** Atharv Patil  

---

## Overview

**MediTrack AI** is a full-stack Python + Flask web application powered by **scikit-learn** that addresses chronic-disease medication non-adherence. Instead of relying on static alarms, MediTrack AI predicts the probability that a patient will miss an upcoming dose using a `RandomForestClassifier`, explains the top behavioral/clinical risk drivers, recommends an adaptive reminder strategy, screens pairwise drug-drug interactions, and provides a TF-IDF NLP medication coach.

## Key Features

- **Smart Medication Dashboard:** Daily dose schedule with one-click Taken/Missed logging, 7-day adherence trend chart, live per-dose AI miss-risk badges, and low-stock refill alerts.
- **AI Miss-Risk Predictor (`scikit-learn`):** Evaluates 8 clinical & behavioral features (age, polypharmacy count, doses/day, time slot, past 7-day adherence, side effects, reminders, caregiver support) to output miss probability and an adaptive reminder plan.
- **Drug-Drug Interaction Checker:** Screens combinations across 12 common chronic-care and OTC medications (e.g., Aspirin + Ibuprofen, Warfarin + Aspirin, Clopidogrel + Omeprazole) with severity tiers and clinical guidance.
- **NLP Health Insights Coach:** Uses `TfidfVectorizer` + cosine similarity to answer patient questions about missed doses, meal timing, side effects, blood sugar/BP tracking, and refills.
- **Medications & Vitals Tracker:** SQLite-backed inventory management and blood pressure / fasting glucose logging.

## Machine Learning Model Performance

Trained on 2,000 clinically grounded dose events (80/20 stratified train-test split):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier (Active)** | **80.2%** | **78.4%** | **88.7%** | **83.2%** | **85.7%** |
| Logistic Regression (Baseline) | 81.0% | — | — | 83.5% | 86.1% |

## Project Structure

```text
meditrack-ai/
├── app.py                     # Flask routes & JSON REST API
├── database.py                # SQLite schema & demo chronic-care seeder
├── requirements.txt           # Python dependencies
├── model/
│   ├── adherence_model.py     # scikit-learn RandomForest training & inference
│   └── interaction_engine.py  # Drug interaction engine & TF-IDF NLP coach
├── static/
│   └── style.css              # Responsive medical dashboard stylesheet
└── templates/
    ├── base.html              # Sidebar navigation & layout
    ├── dashboard.html         # Smart dashboard & 7-day adherence SVG chart
    ├── predictor.html         # Interactive ML miss-risk predictor
    ├── assistant.html         # Drug interaction checker & NLP coach
    └── medications.html       # Prescription inventory & vitals logger
```

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/atharvpatil949-oss/meditrack-ai.git
cd meditrack-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Flask application
python3 app.py
```

Open `http://127.0.0.1:5000` in your browser. The SQLite database (`meditrack.db`) and scikit-learn model (`model/adherence_rf.pkl`) initialize automatically on first launch.

## REST API Endpoints

- `POST /api/predict` — Returns JSON miss probability, risk tier, drivers, and adaptive reminder plan.
- `POST /api/check-interactions` — Screens a JSON list of drug names for pairwise interactions.
- `GET /api/metrics` — Returns active ML model evaluation metrics and feature importances.

## Disclaimer

MediTrack AI is an educational prototype designed for adherence support and awareness. It does not replace professional medical advice, diagnosis, or prescription decisions.
