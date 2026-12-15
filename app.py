"""
MediTrack AI — Smart Medication Tracker & Health Insights Assistant
UN SDG 3: Good Health and Well-Being
Built with Python, Flask, SQLite, and scikit-learn.
"""

from datetime import date, timedelta
from flask import Flask, jsonify, redirect, render_template, request, url_for
from database import get_connection, init_db
from model.adherence_model import load_model_and_metrics, predict_dose_risk
from model.interaction_engine import SUPPORTED_DRUGS, answer_health_query, check_drug_interactions

app = Flask(__name__)

# Initialize SQLite database and ensure ML model is trained & loaded on startup
init_db()
_, MODEL_METRICS = load_model_and_metrics()


def compute_adherence_stats(conn):
    """Compute 7-day adherence percentage, daily breakdown, and low-stock refills."""
    today = date.today()
    start_day = (today - timedelta(days=6)).isoformat()

    rows = conn.execute(
        "SELECT log_date, status FROM dose_logs WHERE log_date >= ? AND status IN ('taken', 'missed')",
        (start_day,),
    ).fetchall()

    taken_total = sum(1 for r in rows if r["status"] == "taken")
    logged_total = len(rows)
    adherence_7d = round((taken_total / logged_total) * 100, 1) if logged_total else 100.0

    # Daily trend for last 7 days
    daily_trend = []
    for i in range(6, -1, -1):
        d = today - timedelta(days=i)
        d_str = d.isoformat()
        day_rows = [r for r in rows if r["log_date"] == d_str]
        t_cnt = sum(1 for r in day_rows if r["status"] == "taken")
        tot = len(day_rows)
        pct = round((t_cnt / tot) * 100) if tot else 0
        daily_trend.append({
            "label": d.strftime("%a"),
            "date": d.strftime("%b %d"),
            "pct": pct,
            "taken": t_cnt,
            "total": tot,
        })

    meds = conn.execute("SELECT * FROM medications ORDER BY id").fetchall()
    low_stock = [m for m in meds if m["pills_remaining"] <= 7]

    return adherence_7d, daily_trend, low_stock, meds


@app.route("/")
def dashboard():
    conn = get_connection()
    today_str = date.today().isoformat()
    adherence_7d, daily_trend, low_stock, meds = compute_adherence_stats(conn)

    # Fetch today's status for each medication
    schedule = []
    num_meds = len(meds)
    for m in meds:
        log = conn.execute(
            "SELECT id, status FROM dose_logs WHERE med_id = ? AND log_date = ?",
            (m["id"], today_str),
        ).fetchone()
        if not log:
            conn.execute(
                "INSERT INTO dose_logs (med_id, log_date, status) VALUES (?, ?, 'pending')",
                (m["id"], today_str),
            )
            conn.commit()
            log = conn.execute(
                "SELECT id, status FROM dose_logs WHERE med_id = ? AND log_date = ?",
                (m["id"], today_str),
            ).fetchone()

        # Per-medication past 7d adherence
        med_hist = conn.execute(
            "SELECT status FROM dose_logs WHERE med_id = ? AND status IN ('taken', 'missed')",
            (m["id"],),
        ).fetchall()
        med_adh = (
            sum(1 for r in med_hist if r["status"] == "taken") / len(med_hist)
            if med_hist
            else 0.85
        )

        # Live ML risk prediction for this dose
        risk = predict_dose_risk({
            "age": 56,
            "num_daily_meds": num_meds,
            "doses_per_day": 2 if m["name"] == "Metformin" else 1,
            "time_of_day": m["schedule_slot"].lower(),
            "past_7d_adherence": med_adh,
            "side_effects_reported": m["side_effects"],
            "reminder_enabled": m["reminder_enabled"],
            "caregiver_support": 0,
        })

        schedule.append({
            "med": dict(m),
            "log_id": log["id"],
            "status": log["status"],
            "med_adherence": round(med_adh * 100),
            "risk": risk,
        })

    taken_today = sum(1 for s in schedule if s["status"] == "taken")
    high_risk_count = sum(1 for s in schedule if s["risk"]["risk_level"] == "High")
    latest_vital = conn.execute(
        "SELECT * FROM health_vitals ORDER BY recorded_date DESC, id DESC LIMIT 1"
    ).fetchone()
    conn.close()

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        schedule=schedule,
        adherence_7d=adherence_7d,
        daily_trend=daily_trend,
        low_stock=low_stock,
        taken_today=taken_today,
        total_today=len(schedule),
        high_risk_count=high_risk_count,
        latest_vital=latest_vital,
        metrics=MODEL_METRICS,
    )


@app.route("/log-dose/<int:log_id>/<status>", methods=["POST"])
def log_dose(log_id, status):
    if status not in ("taken", "missed", "pending"):
        return redirect(url_for("dashboard"))
    conn = get_connection()
    row = conn.execute("SELECT med_id, status FROM dose_logs WHERE id = ?", (log_id,)).fetchone()
    if row:
        prev_status = row["status"]
        conn.execute("UPDATE dose_logs SET status = ? WHERE id = ?", (status, log_id))
        if status == "taken" and prev_status != "taken":
            conn.execute(
                "UPDATE medications SET pills_remaining = MAX(0, pills_remaining - 1) WHERE id = ?",
                (row["med_id"],),
            )
        conn.commit()
    conn.close()
    return redirect(url_for("dashboard"))


@app.route("/predictor", methods=["GET", "POST"])
def predictor():
    # Default sample profile for immediate demonstration
    form_data = {
        "age": 62,
        "num_daily_meds": 5,
        "doses_per_day": 3,
        "time_of_day": "afternoon",
        "past_7d_adherence": 65,
        "side_effects_reported": 1,
        "reminder_enabled": 0,
        "caregiver_support": 0,
    }

    if request.method == "POST":
        form_data = {
            "age": int(request.form.get("age", 62)),
            "num_daily_meds": int(request.form.get("num_daily_meds", 5)),
            "doses_per_day": int(request.form.get("doses_per_day", 3)),
            "time_of_day": request.form.get("time_of_day", "afternoon"),
            "past_7d_adherence": int(request.form.get("past_7d_adherence", 65)),
            "side_effects_reported": 1 if request.form.get("side_effects_reported") else 0,
            "reminder_enabled": 1 if request.form.get("reminder_enabled") else 0,
            "caregiver_support": 1 if request.form.get("caregiver_support") else 0,
        }

    prediction = predict_dose_risk({
        **form_data,
        "past_7d_adherence": form_data["past_7d_adherence"] / 100.0,
    })

    return render_template(
        "predictor.html",
        active_page="predictor",
        form_data=form_data,
        prediction=prediction,
        metrics=MODEL_METRICS,
    )


@app.route("/assistant", methods=["GET", "POST"])
def assistant():
    conn = get_connection()
    adherence_7d, _, _, meds = compute_adherence_stats(conn)
    active_med_names = sorted({m["name"] for m in meds})
    conn.close()

    selected_drugs = ["Aspirin", "Ibuprofen", "Metformin"]
    user_query = "I missed my afternoon Metformin dose — what should I do?"
    interaction_results = None
    ai_reply = None

    if request.method == "POST":
        action = request.form.get("action", "")
        if action == "check_interactions":
            selected_drugs = request.form.getlist("drugs")
            interaction_results = check_drug_interactions(selected_drugs)
            ai_reply = answer_health_query(user_query, active_med_names, adherence_7d)
        elif action == "ask_ai":
            user_query = request.form.get("query", "").strip()
            ai_reply = answer_health_query(user_query, active_med_names, adherence_7d)
            interaction_results = check_drug_interactions(selected_drugs)
    else:
        interaction_results = check_drug_interactions(selected_drugs)
        ai_reply = answer_health_query(user_query, active_med_names, adherence_7d)

    return render_template(
        "assistant.html",
        active_page="assistant",
        supported_drugs=SUPPORTED_DRUGS,
        selected_drugs=selected_drugs,
        interaction_results=interaction_results,
        user_query=user_query,
        ai_reply=ai_reply,
        active_med_names=active_med_names,
    )


@app.route("/medications", methods=["GET", "POST"])
def medications():
    conn = get_connection()
    if request.method == "POST":
        form_type = request.form.get("form_type", "")
        if form_type == "add_med":
            name = request.form.get("name", "").strip()
            dosage = request.form.get("dosage", "").strip()
            condition_name = request.form.get("condition_name", "").strip()
            schedule_slot = request.form.get("schedule_slot", "Morning")
            schedule_time = request.form.get("schedule_time", "08:00 AM").strip()
            food_note = request.form.get("food_note", "With water").strip()
            pills_remaining = int(request.form.get("pills_remaining", 30))
            reminder_enabled = 1 if request.form.get("reminder_enabled") else 0
            side_effects = 1 if request.form.get("side_effects") else 0
            if name and dosage:
                cur = conn.execute(
                    """
                    INSERT INTO medications (name, dosage, condition_name, schedule_slot, schedule_time, food_note, pills_remaining, reminder_enabled, side_effects)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (name, dosage, condition_name or "General Care", schedule_slot, schedule_time, food_note, pills_remaining, reminder_enabled, side_effects),
                )
                conn.execute(
                    "INSERT INTO dose_logs (med_id, log_date, status) VALUES (?, ?, 'pending')",
                    (cur.lastrowid, date.today().isoformat()),
                )
                conn.commit()
        elif form_type == "add_vital":
            systolic = int(request.form.get("systolic_bp", 125))
            diastolic = int(request.form.get("diastolic_bp", 80))
            glucose = int(request.form.get("fasting_glucose", 118))
            note = request.form.get("note", "").strip()
            conn.execute(
                "INSERT INTO health_vitals (recorded_date, systolic_bp, diastolic_bp, fasting_glucose, note) VALUES (?, ?, ?, ?, ?)",
                (date.today().isoformat(), systolic, diastolic, glucose, note),
            )
            conn.commit()
        elif form_type == "delete_med":
            med_id = int(request.form.get("med_id", 0))
            conn.execute("DELETE FROM dose_logs WHERE med_id = ?", (med_id,))
            conn.execute("DELETE FROM medications WHERE id = ?", (med_id,))
            conn.commit()
        conn.close()
        return redirect(url_for("medications"))

    meds = conn.execute("SELECT * FROM medications ORDER BY id").fetchall()
    vitals = conn.execute("SELECT * FROM health_vitals ORDER BY recorded_date DESC, id DESC").fetchall()
    conn.close()
    return render_template(
        "medications.html",
        active_page="medications",
        meds=meds,
        vitals=vitals,
    )


# --- JSON REST API Endpoints ---

@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True, silent=True) or {}
    return jsonify(predict_dose_risk(payload))


@app.route("/api/check-interactions", methods=["POST"])
def api_check_interactions():
    payload = request.get_json(force=True, silent=True) or {}
    drugs = payload.get("drugs", [])
    return jsonify({"drugs": drugs, "interactions": check_drug_interactions(drugs)})


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify(MODEL_METRICS)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
