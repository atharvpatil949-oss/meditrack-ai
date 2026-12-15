"""
MediTrack AI — SQLite Persistence & Demo Patient Seeder
"""

import os
import sqlite3
from datetime import date, timedelta

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meditrack.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS medications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            dosage TEXT NOT NULL,
            condition_name TEXT NOT NULL,
            schedule_slot TEXT NOT NULL,
            schedule_time TEXT NOT NULL,
            food_note TEXT NOT NULL,
            pills_remaining INTEGER NOT NULL DEFAULT 30,
            reminder_enabled INTEGER NOT NULL DEFAULT 1,
            side_effects INTEGER NOT NULL DEFAULT 0
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS dose_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            med_id INTEGER NOT NULL,
            log_date TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('taken', 'missed', 'pending')),
            FOREIGN KEY (med_id) REFERENCES medications(id) ON DELETE CASCADE
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS health_vitals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_date TEXT NOT NULL,
            systolic_bp INTEGER NOT NULL,
            diastolic_bp INTEGER NOT NULL,
            fasting_glucose INTEGER NOT NULL,
            note TEXT
        )
    """)

    # Seed realistic demo chronic-care data if empty
    cur.execute("SELECT COUNT(*) FROM medications")
    if cur.fetchone()[0] == 0:
        seed_meds = [
            ("Metformin", "500 mg", "Type 2 Diabetes", "Morning", "08:00 AM", "Take with breakfast", 24, 1, 0),
            ("Amlodipine", "5 mg", "Hypertension", "Morning", "08:30 AM", "With or without food", 18, 1, 0),
            ("Metformin", "500 mg", "Type 2 Diabetes", "Afternoon", "01:30 PM", "Take after lunch", 6, 0, 1),
            ("Atorvastatin", "20 mg", "Cholesterol Control", "Night", "09:30 PM", "Take after dinner", 21, 1, 0),
            ("Aspirin", "75 mg", "Cardioprotection", "Evening", "07:00 PM", "Take with water after meal", 14, 1, 0),
        ]
        cur.executemany("""
            INSERT INTO medications (name, dosage, condition_name, schedule_slot, schedule_time, food_note, pills_remaining, reminder_enabled, side_effects)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, seed_meds)

        today = date.today()
        # 7 days of historical dose logs (days -6 to -1) + today's partial progress
        # Deterministic realistic pattern showing afternoon/night slip-ups
        history_patterns = {
            1: ["taken", "taken", "taken", "taken", "taken", "taken"],
            2: ["taken", "taken", "taken", "missed", "taken", "taken"],
            3: ["missed", "taken", "missed", "taken", "missed", "taken"],
            4: ["taken", "missed", "taken", "taken", "taken", "missed"],
            5: ["taken", "taken", "taken", "taken", "missed", "taken"],
        }
        for med_id, statuses in history_patterns.items():
            for offset, st in enumerate(statuses):
                d = (today - timedelta(days=6 - offset)).isoformat()
                cur.execute(
                    "INSERT INTO dose_logs (med_id, log_date, status) VALUES (?, ?, ?)",
                    (med_id, d, st),
                )
        # Today's initial schedule state
        today_str = today.isoformat()
        today_statuses = [(1, "taken"), (2, "taken"), (3, "pending"), (4, "pending"), (5, "pending")]
        for med_id, st in today_statuses:
            cur.execute(
                "INSERT INTO dose_logs (med_id, log_date, status) VALUES (?, ?, ?)",
                (med_id, today_str, st),
            )

        vitals_seed = [
            ((today - timedelta(days=6)).isoformat(), 138, 88, 146, "Missed afternoon Metformin yesterday"),
            ((today - timedelta(days=4)).isoformat(), 134, 85, 138, "After morning walk"),
            ((today - timedelta(days=2)).isoformat(), 130, 82, 129, "Consistent morning doses"),
            (today_str, 126, 80, 121, "Feeling energetic, BP improving"),
        ]
        cur.executemany("""
            INSERT INTO health_vitals (recorded_date, systolic_bp, diastolic_bp, fasting_glucose, note)
            VALUES (?, ?, ?, ?, ?)
        """, vitals_seed)

    conn.commit()
    conn.close()
