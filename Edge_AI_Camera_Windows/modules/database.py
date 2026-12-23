import sqlite3, json
from pathlib import Path
from datetime import datetime
DB=Path("outputs/edge_ai_history.db")
def connect():
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, created_at TEXT, detections TEXT, weather TEXT, confidence REAL)""")
    return c
def save_result(detections,weather,confidence):
    with connect() as c:
        c.execute("INSERT INTO history(created_at,detections,weather,confidence) VALUES(?,?,?,?)",
                  (datetime.now().isoformat(timespec="seconds"),json.dumps(detections),weather,confidence))
def get_history():
    with connect() as c: return c.execute("SELECT id,created_at,detections,weather,confidence FROM history ORDER BY id DESC LIMIT 100").fetchall()
