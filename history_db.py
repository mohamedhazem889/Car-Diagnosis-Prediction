import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "diagnosis_history.db"


def _ensure_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            make TEXT,
            model TEXT,
            year INTEGER,
            obd_data TEXT,
            predictions TEXT,
            safety_rules TEXT,
            problem TEXT,
            reasoning TEXT,
            fix TEXT,
            confidence TEXT,
            safety_flag BOOLEAN,
            investigation_log TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_diagnosis(
    vehicle_info: dict,
    obd_data: dict,
    predictions: list,
    safety_rules: list,
    diagnosis: dict,
    investigation_log: list = None,
) -> dict:
    """Save a diagnosis to the history database."""
    _ensure_db()

    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO diagnoses (
            timestamp, make, model, year, obd_data, predictions,
            safety_rules, problem, reasoning, fix, confidence,
            safety_flag, investigation_log
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        vehicle_info.get("make", ""),
        vehicle_info.get("model", ""),
        vehicle_info.get("year", 0),
        json.dumps(obd_data),
        json.dumps(predictions),
        json.dumps(safety_rules),
        diagnosis.get("problem", ""),
        diagnosis.get("reasoning", ""),
        diagnosis.get("fix", ""),
        diagnosis.get("confidence", "medium"),
        diagnosis.get("safety_flag", False),
        json.dumps(investigation_log or []),
    ))

    diagnosis_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return {
        "success": True,
        "id": diagnosis_id,
        "message": f"Diagnosis #{diagnosis_id} saved to history",
    }


def get_history(limit: int = 20) -> list:
    """Get recent diagnosis history."""
    _ensure_db()

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM diagnoses ORDER BY timestamp DESC LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        results.append({
            "id": row["id"],
            "timestamp": row["timestamp"],
            "make": row["make"],
            "model": row["model"],
            "year": row["year"],
            "problem": row["problem"],
            "confidence": row["confidence"],
            "safety_flag": bool(row["safety_flag"]),
        })

    return results


def get_diagnosis_by_id(diagnosis_id: int) -> dict:
    """Get a specific diagnosis by ID."""
    _ensure_db()

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM diagnoses WHERE id = ?", (diagnosis_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return {"error": "Diagnosis not found"}

    return {
        "id": row["id"],
        "timestamp": row["timestamp"],
        "make": row["make"],
        "model": row["model"],
        "year": row["year"],
        "obd_data": json.loads(row["obd_data"]) if row["obd_data"] else {},
        "predictions": json.loads(row["predictions"]) if row["predictions"] else [],
        "safety_rules": json.loads(row["safety_rules"]) if row["safety_rules"] else [],
        "problem": row["problem"],
        "reasoning": row["reasoning"],
        "fix": row["fix"],
        "confidence": row["confidence"],
        "safety_flag": bool(row["safety_flag"]),
        "investigation_log": json.loads(row["investigation_log"]) if row["investigation_log"] else [],
    }


def get_vehicle_history(make: str, model: str) -> list:
    """Get all diagnoses for a specific vehicle."""
    _ensure_db()

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM diagnoses WHERE make = ? AND model = ? ORDER BY timestamp DESC
    """, (make, model))

    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        results.append({
            "id": row["id"],
            "timestamp": row["timestamp"],
            "year": row["year"],
            "problem": row["problem"],
            "confidence": row["confidence"],
        })

    return results


def get_statistics() -> dict:
    """Get diagnosis statistics."""
    _ensure_db()

    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM diagnoses")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM diagnoses WHERE safety_flag = 1")
    safety_count = cursor.fetchone()[0]

    cursor.execute("SELECT make, COUNT(*) as cnt FROM diagnoses GROUP BY make ORDER BY cnt DESC LIMIT 5")
    top_makes = [{"make": row[0], "count": row[1]} for row in cursor.fetchall()]

    cursor.execute("SELECT confidence, COUNT(*) as cnt FROM diagnoses GROUP BY confidence")
    conf_dist = {row[0]: row[1] for row in cursor.fetchall()}

    conn.close()

    return {
        "total_diagnoses": total,
        "safety_alerts": safety_count,
        "top_makes": top_makes,
        "confidence_distribution": conf_dist,
    }
