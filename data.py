"""Data layer. Live feed: pulls scans from Firebase every few seconds, so a
card scan on the ESP32 shows up here without restarting anything.
Everything below keeps the same names as before (RECORDS, CLASS_DAYS, TODAY,
YESTERDAY, resolve_student, resolve_date, records_on), so nothing above this
file needs to change.
"""
import csv
import json
import os
import threading
import time
import urllib.request
from datetime import date, timedelta

CSV_PATH = os.path.join(os.path.dirname(__file__), "attendance.csv")

# ===== LIVE DATA SOURCE (NEW) =====
# Same database your ESP32 writes to. No trailing slash.
FIREBASE_URL = "https://attendance-f2605-default-rtdb.asia-southeast1.firebasedatabase.app"
FIREBASE_KEY = os.environ.get("FIREBASE_KEY", "322958781354")   # "" if your rules need no key
REFRESH_SECONDS = 10                                            # how often to pull new scans

# Same mapping your ESP32 sketch hardcodes in getUsername()
STUDENTS = {
    "Montro": "7A19A904",
    "Sayan":  "F43D6D05",
    "Rocky":  "A3B21C77",
    "Priya":  "B33E6C05",
    "Arjun":  "88C10B45",
    "Nisha":  "43709E04",
    "Dev":    "C2091F63",
    "Tanya":  "9B6D4E18",
}
UID_TO_NAME = {uid: name for name, uid in STUDENTS.items()}


def _load_csv():
    """Offline fallback: the old attendance.csv."""
    with open(CSV_PATH, newline="") as f:
        return list(csv.DictReader(f))


def _load_firebase():
    """Read /attendance from Firebase -> [{date, time, uid, name}, ...]."""
    url = f"{FIREBASE_URL}/attendance.json"
    if FIREBASE_KEY:
        url += f"?auth={FIREBASE_KEY}"

    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.load(resp) or {}

    items = data.values() if isinstance(data, dict) else data
    rows = []
    for rec in items:
        if not isinstance(rec, dict):
            continue
        uid = str(rec.get("uid", "")).strip().upper()
        day = rec.get("date")
        t = rec.get("time")
        if not (uid and day and t):
            continue            # skip old-format records that have no date
        name = rec.get("name") or UID_TO_NAME.get(uid, "Unknown")
        rows.append({"date": day, "time": t, "uid": uid, "name": name})
    return rows


def load_records():
    """[{date, time, uid, name}, ...] sorted by date+time.
    Firebase first; falls back to the CSV if Firebase can't be reached."""
    try:
        rows = _load_firebase()
    except Exception as e:
        print(f"[data] Firebase unreachable ({e}); using attendance.csv")
        rows = _load_csv()
    rows.sort(key=lambda r: (r["date"], r["time"]))
    return rows


# ===== LIVE STATE (NEW) =====
# RECORDS and CLASS_DAYS are updated IN PLACE, so files that did
# `from data import RECORDS` still see new scans.
RECORDS = []
CLASS_DAYS = []
TODAY = YESTERDAY = date.today().isoformat()
_lock = threading.Lock()


def _apply(rows):
    global TODAY, YESTERDAY
    rows = sorted(rows, key=lambda r: (r["date"], r["time"]))
    with _lock:
        RECORDS[:] = rows
        CLASS_DAYS[:] = sorted({r["date"] for r in rows})
        TODAY = CLASS_DAYS[-1] if CLASS_DAYS else date.today().isoformat()
        YESTERDAY = CLASS_DAYS[-2] if len(CLASS_DAYS) > 1 else TODAY


def refresh():
    """Pull the latest scans now. Keeps the old data if the pull fails."""
    try:
        _apply(_load_firebase())
        return True
    except Exception as e:
        print(f"[data] refresh failed, keeping last data: {e}")
        return False


def _auto_refresh_loop():
    while True:
        time.sleep(REFRESH_SECONDS)
        refresh()


def get_today():
    """Use this (instead of importing TODAY) if you need the value to stay live."""
    return TODAY


def resolve_student(name):
    """Fuzzy-ish name lookup: case-insensitive, prefix match."""
    if not name:
        return None
    n = name.strip().lower()
    for s in STUDENTS:
        if s.lower() == n:
            return s
    for s in STUDENTS:
        if s.lower().startswith(n):
            return s
    return None


def resolve_date(text):
    """'today' / 'yesterday' / '2026-09-15' -> ISO date string."""
    if not text:
        return TODAY
    t = text.strip().strip(".'\"").lower()
    if t in ("", "today"):
        return TODAY
    if t == "yesterday":
        return YESTERDAY
    try:
        return date.fromisoformat(t).isoformat()
    except ValueError:
        return TODAY


def records_on(day):
    return [r for r in RECORDS if r["date"] == day]


# ===== START (NEW) =====
_apply(load_records())
threading.Thread(target=_auto_refresh_loop, daemon=True).start()