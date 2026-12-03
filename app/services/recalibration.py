from datetime import datetime, timezone

from app.config import settings
from app.services.db import run

MIN_SAMPLES = 3      # minimum verifications before anything changes
STEP = 0.05          # how much a threshold moves each time
HIGH_FP_RATE = 0.40  # above this: too many false alarms
LOW_FP_RATE = 0.15   # below this: alerts are reliable
MAX_HIGH = 0.95
MIN_HIGH = 0.30


def init_recal_table():
    run("""
        CREATE TABLE IF NOT EXISTS recalibrations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            old_high REAL NOT NULL,
            new_high REAL NOT NULL,
            old_medium REAL NOT NULL,
            new_medium REAL NOT NULL,
            false_positive_rate REAL NOT NULL,
            sample_size INTEGER NOT NULL,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)


def current_thresholds():
    rows = run(
        "SELECT new_high, new_medium FROM recalibrations ORDER BY id DESC LIMIT 1",
        fetch=True,
    )
    if rows:
        return {"high_risk": rows[0]["new_high"], "medium_risk": rows[0]["new_medium"]}
    t = settings["alert_thresholds"]
    return {"high_risk": t["high_risk"], "medium_risk": t["medium_risk"]}


def recalibrate():
    rows = run(
        "SELECT result, COUNT(*) AS n FROM verifications GROUP BY result",
        fetch=True,
    )
    counts = {r["result"]: r["n"] for r in rows}
    confirmed = counts.get("confirmed", 0)
    false_pos = counts.get("false_positive", 0)
    total = confirmed + false_pos
    old = current_thresholds()

    if total < MIN_SAMPLES:
        return {
            "changed": False,
            "reason": f"Need at least {MIN_SAMPLES} field verifications, have {total}",
            "thresholds": old,
        }

    fp_rate = round(false_pos / total, 2)

    if fp_rate > HIGH_FP_RATE:
        delta = STEP
        reason = f"False-positive rate {fp_rate} is high: raising threshold to reduce false alarms"
    elif fp_rate < LOW_FP_RATE:
        delta = -STEP
        reason = f"False-positive rate {fp_rate} is low: lowering threshold to catch more risk"
    else:
        return {
            "changed": False,
            "reason": f"False-positive rate {fp_rate} is acceptable: no change",
            "thresholds": old,
        }

    new_high = round(min(MAX_HIGH, max(MIN_HIGH, old["high_risk"] + delta)), 2)
    new_medium = round(max(0.2, min(new_high - 0.1, old["medium_risk"] + delta)), 2)

    run(
        "INSERT INTO recalibrations "
        "(old_high, new_high, old_medium, new_medium, false_positive_rate, "
        "sample_size, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            old["high_risk"], new_high, old["medium_risk"], new_medium,
            fp_rate, total, reason, datetime.now(timezone.utc).isoformat(),
        ),
    )
    return {
        "changed": True,
        "reason": reason,
        "false_positive_rate": fp_rate,
        "sample_size": total,
        "old": old,
        "new": {"high_risk": new_high, "medium_risk": new_medium},
    }