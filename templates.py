"""Deterministic template phrasing for a tool result. This is the ONLY way
answers get phrased now — there is no second LLM call to write the sentence
(see llm.py's docstring for why: it roughly halved real-world latency,
since every question used to pay for two sequential model round trips).

The tradeoff, stated plainly: a template will never produce prose as
natural as a model would. What it will always do is say exactly what the
data says, with zero risk of a small model transposing a number while
"helpfully" rephrasing it (see the get_attendance_report/generate_daily_report
entry below — that was a real, previously observed bug when a model was
phrasing this specific nested structure).
"""


def _names(lst):
    if not lst:
        return "nobody"
    if len(lst) == 1:
        return lst[0]
    return ", ".join(lst[:-1]) + " and " + lst[-1]


def describe(fn, r):
    """Turn one function's raw result into a sentence."""
    if "error" in r:
        return r["error"]
    if fn == "get_present_students":
        return f"{r['count']} present on {r['date']}: {_names(r['students'])}."
    if fn == "get_absent_students":
        return f"{r['count']} absent on {r['date']}: {_names(r['students'])}."
    if fn == "get_present_count":
        return f"{r['present']} of {r['total']} present on {r['date']}."
    if fn == "get_absent_count":
        return f"{r['absent']} of {r['total']} absent on {r['date']}."
    if fn in ("get_attendance_count", "get_attendance_percentage"):
        p = f" That is {r['percentage']}%." if "percentage" in r else ""
        return f"On {r['date']}, {r['present']} of {r['total']} present, {r['absent']} absent.{p}"
    if fn == "get_student_status":
        return (f"{r['student']} checked in at {r['arrival_time']} on {r['date']}."
                if r["present"] else f"{r['student']} is absent on {r['date']}.")
    if fn == "get_student_attendance":
        return (f"{r['student']} is at {r['percentage']}% — "
                f"{r['classes_attended']} of {r['total_classes']} classes, "
                f"{r['classes_missed']} missed.")
    if fn == "get_student_absences":
        if not r["dates"]:
            return f"{r['student']} has no absences."
        return (f"{r['student']} has missed {r['absences']} classes. "
                f"Most recent: {_names(r['dates'])}.")
    if fn == "get_student_presences":
        if not r["dates"]:
            return f"{r['student']} has no attendance on record."
        return (f"{r['student']} has attended {r['presences']} classes. "
                f"Most recent: {_names(r['dates'])}.")
    if fn == "get_student_last_attendance":
        return (f"Yesterday ({r['date']}), {r['student']} checked in at {r['arrival_time']}."
                if r["present"] else f"Yesterday ({r['date']}), {r['student']} was absent.")
    if fn == "get_student_attendance_history":
        here = [h["date"] for h in r["history"] if h["present"]]
        gone = [h["date"] for h in r["history"] if not h["present"]]
        return (f"{r['student']}, {r['start']} to {r['end']}: present "
                f"{r['present_count']} of {r['classes']} classes. "
                f"Present: {_names(here)}. Absent: {_names(gone)}.")
    if fn in ("get_students_below_threshold", "get_students_above_threshold", "get_students_at_threshold", "get_students_at_percentage"):
        if "below" in fn:
            side = "below"
        elif "above" in fn:
            side = "at or above"
        else:
            side = "at exactly"
        if not r.get("students"):
            return f"No students are {side} {r['threshold']}%."
        who = _names([f"{s['student']} ({s['percentage']}%)" for s in r["students"]])
        count_str = f"{r['count']} student" if r['count'] == 1 else f"{r['count']} students"
        return f"{count_str} {side} {r['threshold']}%: {who}."
    if fn == "simulate_attendance":
        conds = []
        if r.get("future_present", 0) > 0:
            p_cnt = r["future_present"]
            conds.append(f"attending {p_cnt} more " + ("class" if p_cnt == 1 else "classes"))
        if r.get("future_absent", 0) > 0:
            a_cnt = r["future_absent"]
            conds.append(f"{a_cnt} more " + ("absence" if a_cnt == 1 else "absences"))
        
        cond_text = f"After {' and '.join(conds)}" if conds else "With no attendance changes"
        return f"{r['student']} is at {r['current']}%. {cond_text}, it would be {r['after']}% ({r['change']:+} points)."

    if fn == "calculate_required_classes":
        s = r["student"]
        cur = r["current_percentage"]
        tgt = r["target"]
        needed = r["classes_needed"]
        if cur >= tgt:
            return f"{s} is currently at {cur}%, which is already at or above {tgt}%."
        c_str = "class" if needed == 1 else "classes"
        return f"{s} is at {cur}% and needs to attend {needed} more {c_str} in a row to reach {tgt}%."

    if fn == "calculate_maximum_absences":
        s = r["student"]
        tgt = r["target"]
        can_miss = r["can_miss"]
        cur = r.get("current_percentage")
        if cur is not None and cur < tgt:
            return f"{s} is currently at {cur}%, which is already below {tgt}%."
        if can_miss == 0:
            return f"{s} is at {cur}% and cannot miss any more classes without dropping below {tgt}%."
        c_str = "class" if can_miss == 1 else "classes"
        return f"{s} can miss {can_miss} more {c_str} before dropping below {tgt}%."
    if fn in ("get_top_students", "get_bottom_students"):
        rows = r.get("top") or r.get("bottom") or []
        if not rows:
            return "No students found."
        return _names([f"{x['student']} {x['percentage']}%" for x in rows]) + "."
    if fn == "rank_students_by_attendance":
        items = []
        for i, x in enumerate(r["ranking"]):
            arr = f" (avg {x['average_arrival']})" if x.get("average_arrival") and x["average_arrival"] != "N/A" else ""
            items.append(f"{i+1}. {x['student']} {x['percentage']}%{arr}")
        return " | ".join(items)
    if fn == "rank_students_by_punctuality":
        return " | ".join(f"{i+1}. {x['student']} avg {x['average_arrival']}"
                          for i, x in enumerate(r["ranking"]))
    if fn == "get_late_students":
        return (f"{r['count']} late on {r['date']} (after {r['cutoff']}): "
                + _names([f"{s['student']} at {s['time']}" for s in r["students"]]) + ".")
    if fn == "get_arrival_statistics":
        return (f"On {r['date']} the earliest scan was {r['earliest']}, "
                f"the latest {r['latest']}, average {r['average']}.")
    if fn == "get_attendance_trend":
        return (f"Over the last {r['days']} class days attendance is {r['direction']} "
                f"({r['change']:+} points).")
    if fn == "get_class_statistics":
        return (f"Class average {r['average_attendance']}%, median {r['median']}%, "
                f"best {r['highest']}%, worst {r['lowest']}%.")
    if fn == "get_day_of_week_patterns":
        return (", ".join(f"{k} {v}%" for k, v in r["by_day"].items())
                + f". Weakest day: {r['worst_day']}.")
    
    if fn == "find_student_by_rfid":
        return f"Card {r['rfid']} belongs to {r['student']}."
    if fn == "find_rfid_by_student":
        return f"{r['student']}'s card is {r['rfid']}."
    if fn == "get_last_scan":
        status_part = f" (Status: {r['status']})" if "status" in r else ""
        if r.get("student") == "Unknown":
            return f"Last scan was an unregistered card ({r['uid']}) on {r['date']} at {r['time']}."
        return f"Last scan: {r['student']} ({r['uid']}) on {r['date']} at {r['time']}{status_part}."
    if fn == "get_unknown_rfid_scans":
        return (f"{r['count']} unregistered card scans on {r['date']}: "
                + _names([f"{s['uid']} at {s['time']}" for s in r["scans"]]) + ".")
    if fn == "get_device_status":
        return (f"Reader {r['esp32_reader']}, gateway {r['esp32_ai_gateway']}, "
                f"Firebase {r['firebase']}, Sheets {r['google_sheets']}. "
                f"Last scan {r['last_scan']}.")
    if fn in ("generate_daily_report", "get_attendance_report"):
        s = r["summary"]
        return (f"Report for {r['date']}: {s['present']}/{s['total']} present "
                f"({s['percentage']}%). Absent: {_names(r['absent'])}. "
                f"Late: {len(r['late'])}. Unknown scans: {r['unknown_scans']}.")
    # easter eggs
    if fn == "attendance_king":
        return f"The Attendance Crown goes to {r['student']} with {r['percentage']}%."
    if fn == "attendance_matrix":
        return r["render"]
    if fn == "attendance_oracle":
        return ("The ancient spreadsheet reveals... today's attendance is "
                f"{r['today']}%. {r['below_75']} students have wandered below 75%.")
    if fn == "attendance_roast":
        return (f"Class average is {r['class_average']}%. {r['worst_student']} is at "
                f"{r['worst_pct']}% — the RFID reader is getting more exercise than they are.")
    return str(r)


def answer(results):
    """Turn a full router.ask() results list into the final spoken-style
    answer, joining one describe() sentence per function that ran."""
    return " ".join(describe(item["function"], item["data"]) for item in results)
