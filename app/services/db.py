import sqlite3

from app.config import BASE_DIR

DB_DIR = BASE_DIR / "data" / "db"
DB_PATH = DB_DIR / "verification.db"


def run(query, params=(), fetch=False):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(query, params)
        rows = [dict(r) for r in cur.fetchall()] if fetch else None
        conn.commit()
        return rows
    finally:
        conn.close()


def init_db():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    run("""
        CREATE TABLE IF NOT EXISTS verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id TEXT NOT NULL,
            engineer_name TEXT NOT NULL,
            result TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            notes TEXT,
            created_at TEXT NOT NULL
        )
    """)