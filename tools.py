"""Every number the assistant ever says comes from a function in here.
The LLM only chooses which one to call and phrases the result — it never
calculates anything itself. That separation is the whole point of the design.
"""
from datetime import date as _date
from statistics import mean

import data
from data import (CLASS_DAYS, RECORDS, STUDENTS, TODAY, UID_TO_NAME, YESTERDAY,
                  records_on, resolve_date, resolve_student)

LATE_CUTOFF = "09:15:00"


# ---------- helpers -------------------------------------------------------

def _present_names(day):
    return sorted({r["name"] for r in records_on(day) if r["name"] in STUDENTS})


def _attendance_pct(student):
    days_attended = len({r["date"] for r in RECORDS if r["name"] == student})
    return round(100 * days_attended / len(CLASS_DAYS), 1), days_attended


def _arrival(student, day):
    hits = [r["time"] for r in records_on(day) if r["name"] == student]
    return min(hits) if hits else None


def _student_punctuality(student):
    """Average arrival time in seconds since midnight, and formatted HH:MM string."""
    times = [t for d in CLASS_DAYS if (t := _arrival(student, d))]
    if not times:
        return 86400 * 2, "N/A"
    secs = mean(int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:]) for t in times)
    avg_sec = int(secs)
    return avg_sec, f"{avg_sec // 3600:02d}:{(avg_sec % 3600) // 60:02d}"


def _clean_threshold(val, default=75):
    if val is None or val == "":
        return float(default)
    if isinstance(val, str):
        val = val.strip().rstrip("%").strip()
    try:
        return float(val)
    except (ValueError, TypeError):
        return float(default)


# ---------- 1. today's attendance ----------------------------------------

def get_present_students(date=None):
    day = resolve_date(date)
    names = _present_names(day)
    return {"date": day, "count": len(names), "students": names}


def get_absent_students(date=None):
    day = resolve_date(date)
    names = sorted(set(STUDENTS) - set(_present_names(day)))
    return {"date": day, "count": len(names), "students": names}


def get_attendance_count(date=None):
    day = resolve_date(date)
    present = len(_present_names(day))
    return {"date": day, "total": len(STUDENTS),
            "present": present, "absent": len(STUDENTS) - present}


def get_attendance_percentage(date=None):
    c = get_attendance_count(date)
    c["percentage"] = round(100 * c["present"] / c["total"], 1)
    return c


# ---------- 2. individual student ----------------------------------------
# Six functions, nothing else (late/tardy questions live in PUNCTUALITY):
#   get_student_status              one specific date (date is REQUIRED)
#   get_student_attendance          overall percentage
#   get_student_absences            last 5 absence dates
#   get_student_presences           last 5 presence dates
#   get_student_last_attendance     status for yesterday (date is implicit)
#   get_student_attendance_history  records from date .. to_date (default today)

_NO_DATE = {"error": "Which date? Say 'today', 'yesterday' or a date like 2026-09-15."}


def get_student_status(student, date=None):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    if not date:
        return dict(_NO_DATE)
    day = resolve_date(date)
    t = _arrival(s, day)
    return {"student": s, "date": day, "present": t is not None,
            "arrival_time": t}


def get_student_attendance(student, **_):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    pct, attended = _attendance_pct(s)
    return {"student": s, "percentage": pct, "classes_attended": attended,
            "total_classes": len(CLASS_DAYS),
            "classes_missed": len(CLASS_DAYS) - attended}


def get_student_absences(student, **_):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    attended = {r["date"] for r in RECORDS if r["name"] == s}
    missed = [d for d in CLASS_DAYS if d not in attended]
    return {"student": s, "absences": len(missed), "dates": missed[-5:]}


def get_student_presences(student, **_):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    attended = sorted({r["date"] for r in RECORDS if r["name"] == s})
    return {"student": s, "presences": len(attended), "dates": attended[-5:]}


def get_student_last_attendance(student, **_):
    """Status for yesterday. The date is fixed internally, whatever the
    caller passes."""
    return get_student_status(student, "yesterday")


def _range_day(text, default):
    """Strict date parse for ranges: today / yesterday / YYYY-MM-DD, else None."""
    if not text:
        return default
    t = str(text).strip().strip(".'\"").lower()
    if t == "today":
        return TODAY
    if t == "yesterday":
        return YESTERDAY
    try:
        return _date.fromisoformat(t).isoformat()
    except ValueError:
        return None


def get_student_attendance_history(student, date=None, to_date=None, **_):
    """Every class day from `date` (start) through `to_date` (end,
    defaults to today), inclusive."""
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    if not date:
        return {"error": "Which start date? Say 'yesterday' or a date like 2026-09-10."}
    start, end = _range_day(date, None), _range_day(to_date, TODAY)
    if start is None or end is None:
        return {"error": "Dates must be 'today', 'yesterday' or YYYY-MM-DD."}
    if start > end:
        return {"error": f"Start date {start} is after end date {end}."}
    days = [d for d in CLASS_DAYS if start <= d <= end]
    if not days:
        return {"error": f"No classes between {start} and {end}."}
    history = [{"date": d, "present": (t := _arrival(s, d)) is not None,
                "arrival_time": t} for d in days]
    return {"student": s, "start": start, "end": end, "classes": len(days),
            "present_count": sum(h["present"] for h in history),
            "history": history}


# ---------- 3. thresholds & eligibility ----------------------------------

def get_students_below_threshold(threshold=75, **_):
    t = _clean_threshold(threshold, 75)
    rows = []
    for s in STUDENTS:
        pct, attended = _attendance_pct(s)
        if pct < t:
            _, avg_str = _student_punctuality(s)
            rows.append({
                "student": s,
                "percentage": pct,
                "classes_attended": attended,
                "total_classes": len(CLASS_DAYS),
                "average_arrival": avg_str,
            })
    rows.sort(key=lambda x: x["percentage"])
    display_t = int(t) if t.is_integer() else t
    return {"threshold": display_t, "count": len(rows), "students": rows}


def get_students_above_threshold(threshold=75, **_):
    t = _clean_threshold(threshold, 75)
    rows = []
    for s in STUDENTS:
        pct, attended = _attendance_pct(s)
        if pct >= t:
            _, avg_str = _student_punctuality(s)
            rows.append({
                "student": s,
                "percentage": pct,
                "classes_attended": attended,
                "total_classes": len(CLASS_DAYS),
                "average_arrival": avg_str,
            })
    rows.sort(key=lambda x: -x["percentage"])
    display_t = int(t) if t.is_integer() else t
    return {"threshold": display_t, "count": len(rows), "students": rows}


def get_students_at_threshold(threshold=75, percentage=None, **_):
    val = percentage if percentage is not None else threshold
    t = _clean_threshold(val, 75)
    rows = []
    for s in STUDENTS:
        pct, attended = _attendance_pct(s)
        if round(pct, 1) == round(t, 1):
            avg_secs, avg_str = _student_punctuality(s)
            rows.append({
                "student": s,
                "percentage": pct,
                "classes_attended": attended,
                "total_classes": len(CLASS_DAYS),
                "average_arrival": avg_str,
                "_punctuality_secs": avg_secs,
            })
    rows.sort(key=lambda x: x["_punctuality_secs"])
    for r in rows:
        r.pop("_punctuality_secs", None)
    display_t = int(t) if t.is_integer() else t
    return {"threshold": display_t, "count": len(rows), "students": rows}


def calculate_required_classes(student, target_percentage=75):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    target = float(target_percentage)
    _, attended = _attendance_pct(s)
    total = len(CLASS_DAYS)
    n = 0
    while 100 * (attended + n) / (total + n) < target and n < 500:
        n += 1
    return {"student": s, "target": target,
            "current_percentage": _attendance_pct(s)[0],
            "classes_needed": n}


def calculate_maximum_absences(student, target_percentage=75):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    target = _clean_threshold(target_percentage, 75)
    cur, attended = _attendance_pct(s)
    total, n = len(CLASS_DAYS), 0
    while 100 * attended / (total + n + 1) >= target and n < 500:
        n += 1
    return {"student": s, "target": target, "current_percentage": cur, "can_miss": n}


# ---------- 4. rankings ---------------------------------------------------

def rank_students_by_attendance(order="desc", **_):
    rows = []
    for s in STUDENTS:
        pct, attended = _attendance_pct(s)
        avg_secs, avg_str = _student_punctuality(s)
        rows.append({
            "student": s,
            "percentage": pct,
            "classes_attended": attended,
            "total_classes": len(CLASS_DAYS),
            "average_arrival": avg_str,
            "_pct": pct,
            "_secs": avg_secs,
        })

    # Best attendance and top punctuality (earliest arrival) first
    rows.sort(key=lambda x: (-x["_pct"], x["_secs"]))

    if order == "asc":
        rows.reverse()

    for r in rows:
        r.pop("_pct", None)
        r.pop("_secs", None)

    return {"order": order, "ranking": rows}


def get_top_students(limit=5, **_):
    try:
        n = int(float(limit)) if limit is not None else 5
    except (ValueError, TypeError):
        n = 5
    return {"top": rank_students_by_attendance("desc")["ranking"][:n]}


def get_bottom_students(limit=5, **_):
    try:
        n = int(float(limit)) if limit is not None else 5
    except (ValueError, TypeError):
        n = 5
    return {"bottom": rank_students_by_attendance("asc")["ranking"][:n]}


# ---------- 5. punctuality ------------------------------------------------

def get_late_students(date=None, cutoff_time=LATE_CUTOFF):
    day = resolve_date(date)
    late = [{"student": r["name"], "time": r["time"]}
            for r in records_on(day)
            if r["name"] in STUDENTS and r["time"] > cutoff_time]
    late.sort(key=lambda x: x["time"])
    return {"date": day, "cutoff": cutoff_time, "count": len(late),
            "students": late}


def get_arrival_statistics(date=None):
    day = resolve_date(date)
    times = sorted(r["time"] for r in records_on(day) if r["name"] in STUDENTS)
    if not times:
        return {"date": day, "error": "No scans on this date."}
    secs = [int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:]) for t in times]
    avg = int(mean(secs))
    return {"date": day, "earliest": times[0], "latest": times[-1],
            "average": f"{avg//3600:02d}:{avg%3600//60:02d}:{avg%60:02d}"}


# ---------- 6. trends & patterns -----------------------------------------

def get_attendance_trend(period=7, **_):
    recent = CLASS_DAYS[-int(period):]
    series = [{"date": d, "percentage": round(100 * len(_present_names(d)) / len(STUDENTS), 1)}
              for d in recent]
    half = len(series) // 2
    first = mean(x["percentage"] for x in series[:half])
    second = mean(x["percentage"] for x in series[half:])
    direction = "improving" if second > first + 1 else \
                "declining" if second < first - 1 else "steady"
    return {"days": len(series), "series": series,
            "change": round(second - first, 1), "direction": direction}


def get_class_statistics(**_):
    pcts = sorted(_attendance_pct(s)[0] for s in STUDENTS)
    return {"average_attendance": round(mean(pcts), 1),
            "highest": pcts[-1], "lowest": pcts[0],
            "median": pcts[len(pcts) // 2], "students": len(pcts)}


def get_day_of_week_patterns(**_):
    from datetime import date as _d
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    buckets = {n: [] for n in names}
    for day in CLASS_DAYS:
        wd = _d.fromisoformat(day).weekday()
        if wd < 5:
            buckets[names[wd]].append(100 * len(_present_names(day)) / len(STUDENTS))
    out = {k: round(mean(v), 1) for k, v in buckets.items() if v}
    worst = min(out, key=out.get)
    return {"by_day": out, "worst_day": worst}


# ---------- 7. what-if simulator -----------------------------------------

def simulate_attendance(student, future_absent=3, future_present=0):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    cur, attended = _attendance_pct(s)
    total = len(CLASS_DAYS)
    a, p = int(future_absent), int(future_present)
    after = round(100 * (attended + p) / (total + p + a), 1)
    return {"student": s, "current": cur, "future_absent": a,
            "future_present": p, "after": after, "change": round(after - cur, 1)}


# ---------- 8. RFID / hardware -------------------------------------------

def find_student_by_rfid(rfid, **_):
    uid = str(rfid).upper().strip()
    return {"rfid": uid, "student": UID_TO_NAME.get(uid, "Unknown / unregistered")}


def find_rfid_by_student(student, **_):
    s = resolve_student(student)
    if not s:
        return {"error": f"No student named '{student}'."}
    return {"student": s, "rfid": STUDENTS[s]}


def get_last_scan(**_):
    if not RECORDS:
        return {"error": "No scan records found."}
    r = RECORDS[-1]
    status = "Late" if r.get("time", "") > LATE_CUTOFF else "On time"
    return {"student": r["name"], "uid": r["uid"],
            "date": r["date"], "time": r["time"],
            "status": status, "is_registered": r["name"] in STUDENTS}


def get_unknown_rfid_scans(date=None):
    day = resolve_date(date)
    rows = [{"uid": r["uid"], "time": r["time"]}
            for r in records_on(day) if r["name"] not in STUDENTS]
    return {"date": day, "count": len(rows), "scans": rows}


def get_device_status(**_):
    last = get_last_scan()
    last_str = f"{last['date']} {last['time']}" if "date" in last else "None"
    return {"esp32_reader": "online", "esp32_ai_gateway": "online",
            "firebase": "connected", "google_sheets": "connected",
            "last_scan": last_str}


# ---------- 9. reports ----------------------------------------------------

def generate_daily_report(date=None):
    day = resolve_date(date)
    return {"date": day,
            "summary": get_attendance_percentage(day),
            "absent": get_absent_students(day)["students"],
            "late": get_late_students(day)["students"],
            "unknown_scans": get_unknown_rfid_scans(day)["count"]}


# ---------- 10. easter eggs ----------------------------------------------

def attendance_king(**_):
    top = rank_students_by_attendance("desc")["ranking"][0]
    return {"easter_egg": "king", "student": top["student"],
            "percentage": top["percentage"]}


def attendance_matrix(**_):
    rows = rank_students_by_attendance("desc")["ranking"]
    bars = [f"{r['student']:<8} {'█' * round(r['percentage'] / 10)}"
            f"{'░' * (10 - round(r['percentage'] / 10))}  {r['percentage']:>5}%"
            for r in rows]
    return {"easter_egg": "matrix", "render": "ATTENDANCE MATRIX\n" + "\n".join(bars)}


def attendance_oracle(**_):
    s = get_attendance_percentage()
    low = get_students_below_threshold(75)["count"]
    return {"easter_egg": "oracle", "today": s["percentage"], "below_75": low}


def attendance_roast(**_):
    st = get_class_statistics()
    worst = get_bottom_students(1)["bottom"][0]
    return {"easter_egg": "roast", "class_average": st["average_attendance"],
            "worst_student": worst["student"], "worst_pct": worst["percentage"]}


def get_present_count(date=None):
    c = get_attendance_count(date)
    return {"date": c["date"], "present": c["present"], "total": c["total"]}


def get_absent_count(date=None):
    c = get_attendance_count(date)
    return {"date": c["date"], "absent": c["absent"], "total": c["total"]}


def get_attendance_report(date=None):
    return generate_daily_report(date)


def rank_students_by_punctuality(**_):
    rows = []
    for s in STUDENTS:
        times = [t for d in CLASS_DAYS if (t := _arrival(s, d))]
        if times:
            secs = mean(int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:]) for t in times)
            rows.append({"student": s,
                         "average_arrival": f"{int(secs)//3600:02d}:{int(secs)%3600//60:02d}"})
    rows.sort(key=lambda x: x["average_arrival"])
    return {"ranking": rows}


# ---------- registry ------------------------------------------------------
# Only names in here can ever be executed. The LLM's output is checked
# against this dict before anything runs.

TOOLS = {f.__name__: f for f in [
    get_present_students, get_absent_students, get_attendance_count,
    get_attendance_percentage, get_student_status, get_student_attendance,
    get_student_absences, get_student_presences,
    get_student_last_attendance, get_student_attendance_history,
    get_students_below_threshold, get_students_above_threshold,
    get_students_at_threshold,
    calculate_required_classes, calculate_maximum_absences,
    rank_students_by_attendance, get_top_students, get_bottom_students,
    get_late_students, get_arrival_statistics, get_attendance_trend,
    get_class_statistics, get_day_of_week_patterns, simulate_attendance,
    find_student_by_rfid, find_rfid_by_student, get_last_scan,
    get_unknown_rfid_scans, get_device_status, generate_daily_report,
    attendance_king, attendance_matrix, attendance_oracle, attendance_roast,
    get_present_count, get_absent_count, get_attendance_report,
    rank_students_by_punctuality,
]}
TOOLS["get_students_at_percentage"] = get_students_at_threshold


def _validate_common(args, name=None):
    """Checked once, here, instead of inside every one of the functions in
    TOOLS. Both the
    regex pipeline (intents.py) and the LLM router (router.py) end up
    calling tools.call(), so this is the one place a bad student name or
    an out-of-range date is guaranteed to be caught before any arithmetic
    runs on it.
    """
    if not args:
        return None

    student = args.get("student")
    if student is not None and resolve_student(student) is None:
        return {"error": "student not found"}

    # A history range may legitimately start on a non-class day (a weekend),
    # so it validates its own dates instead.
    date = args.get("date")
    if date is not None and name != "get_student_attendance_history":
        resolved = resolve_date(date)
        if resolved not in CLASS_DAYS:
            return {"error": f"no classes on {resolved}"}

    return None


def call(name, args):
    """Safe dispatch: unknown names, bad args, unknown students and
    dates with no class session all fail cleanly instead of computing
    nonsense or crashing."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown function '{name}'."}
    invalid = _validate_common(args or {}, name)
    if invalid:
        return invalid
    try:
        return fn(**(args or {}))
    except (TypeError, ValueError) as e:
        return {"error": f"Bad arguments for {name}: {e}"}
