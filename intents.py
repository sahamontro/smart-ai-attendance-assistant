"""Regex-only fast path for canonical questions.

router.classify() already tells us the category for free (no LLM). For a
big share of real questions within any wired category, the *function* and
its *arguments* are just as regex-detectable as the category was — "who is
absent today" doesn't need a model to know it means get_absent_students on
today's date. This module tries to resolve those in pure Python; anything
it isn't confident about returns None, and the caller (router.ask) falls
through to the existing LLM pipeline exactly as before. This is a fast
LANE, not a replacement — correctness on the hard cases still comes from
the model.

On a hit, this module is the only reason the function-selection LLM call
gets skipped — phrasing was never a separate LLM call to skip in the first
place anymore; templates.answer()/describe() phrase every result, fast-path
or slow-path alike (see assistant.py and llm.py's docstrings for why that
second call was removed).

Scope: all 7 wired categories (DATE, STUDENT, THRESHOLD, PUNCTUALITY,
TRENDS, SIMULATION, HARDWARE — see router.WIRED_CATEGORIES). To add a new
one, write a `_resolve_<category>(question)` function returning either
    {"function": name, "args": {...}}
or None, and add it to _HANDLERS below.
"""
import re

import data

# ---------------------------------------------------------------------
# Shared entity extraction (date, student name, a bare number)
# ---------------------------------------------------------------------
# NOTE: duplicated in miniature from router.py's MONTH_NAMES/HAS_NAME
# rather than imported, to avoid a router <-> intents circular import
# (router will import this module). Worth hoisting into data.py as a
# single shared source later if this drifts out of sync.

MONTH_NAMES = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Sept|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

_MONTH_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

DEFAULT_YEAR = 2026  # matches the convention already used in prompts.py's DATE prompt

ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
RELATIVE_DATE = re.compile(r"\b(today|yesterday)\b", re.I)
MONTH_DAY = re.compile(
    rf"\b(?P<month>{MONTH_NAMES})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(?P<year>\d{{4}}))?\b", re.I)
DAY_MONTH = re.compile(
    rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{MONTH_NAMES})(?:\s*,?\s*(?P<year>\d{{4}}))?\b", re.I)

NAMES = sorted(data.STUDENTS, key=len, reverse=True)
HAS_NAME = re.compile(r"\b(" + "|".join(NAMES) + r")\b", re.I)

WEEKDAY = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)

NUMBER = re.compile(r"\b(\d+)\b")


def _month_match_to_iso(m):
    month = _MONTH_NUM.get(m.group("month").rstrip(".").lower())
    if month is None:
        return None
    day = int(m.group("day"))
    year = int(m.group("year")) if m.group("year") else DEFAULT_YEAR
    try:
        from datetime import date as _d
        return _d(year, month, day).isoformat()
    except ValueError:
        return None


DAY_BEFORE = re.compile(r"(?:the\s+)?day\s+before\s+(?P<target>.+)", re.I)
DAY_AFTER = re.compile(r"(?:the\s+)?day\s+after\s+(?P<target>.+)", re.I)
PREVIOUS_DAY = re.compile(r"\b(?:previous|last)\s+(?:attendance|class)\s+day\b|\bprevious class\b", re.I)


def _get_recent_weekday_map():
    from datetime import date as _d
    wmap = {}
    for day_str in reversed(data.CLASS_DAYS):
        try:
            wname = _d.fromisoformat(day_str).strftime("%A").lower()
            if wname not in wmap:
                wmap[wname] = day_str
        except ValueError:
            pass
    return wmap


def extract_date(question):
    """Returns (iso_date_or_None, matched_count). matched_count > 1 means
    the caller should bail to the slow path rather than guess.
    """
    if PREVIOUS_DAY.search(question):
        return "yesterday", 1

    m_before = DAY_BEFORE.search(question)
    if m_before:
        sub_iso, _ = extract_date(m_before.group("target"))
        if sub_iso and sub_iso not in ("today", "yesterday"):
            try:
                from datetime import date as _d, timedelta as _td
                d_obj = _d.fromisoformat(sub_iso) - _td(days=1)
                return d_obj.isoformat(), 1
            except ValueError:
                pass

    m_after = DAY_AFTER.search(question)
    if m_after:
        sub_iso, _ = extract_date(m_after.group("target"))
        if sub_iso and sub_iso not in ("today", "yesterday"):
            try:
                from datetime import date as _d, timedelta as _td
                d_obj = _d.fromisoformat(sub_iso) + _td(days=1)
                return d_obj.isoformat(), 1
            except ValueError:
                pass

    m_wk = WEEKDAY.search(question)
    if m_wk:
        wname = m_wk.group(0).lower()
        wmap = _get_recent_weekday_map()
        if wname in wmap:
            return wmap[wname], 1

    tokens = (ISO_DATE.findall(question) + RELATIVE_DATE.findall(question)
              + MONTH_DAY.findall(question) + DAY_MONTH.findall(question))
    if len(tokens) > 1:
        return None, len(tokens)

    m = ISO_DATE.search(question)
    if m:
        return m.group(0), 1
    m = RELATIVE_DATE.search(question)
    if m:
        return m.group(0).lower(), 1
    m = MONTH_DAY.search(question)
    if m:
        return _month_match_to_iso(m), 1
    m = DAY_MONTH.search(question)
    if m:
        return _month_match_to_iso(m), 1
    return None, 0  # nothing mentioned -> caller defaults to "today"


def extract_student(question):
    m = HAS_NAME.search(question)
    return m.group(0) if m else None


def extract_number(question):
    m = NUMBER.search(question)
    return int(m.group(1)) if m else None


def _single_match(patterns, question):
    """Walks an ordered (pattern, function_name) list and returns the one
    DISTINCT function it matched — or None if zero matched, or if two or
    more different functions were implied at once.
    """
    matched = []
    for pat, name in patterns:
        if pat.search(question) and name not in matched:
            matched.append(name)
    return matched[0] if len(matched) == 1 else None


# ---------------------------------------------------------------------
# DATE category
# ---------------------------------------------------------------------
_DATE_PATTERNS = [
    (re.compile(r"\b(report|summary|briefing)\b", re.I), "get_attendance_report"),
    (re.compile(r"\b(percentage|attendance rate)\b|%", re.I), "get_attendance_percentage"),
    (re.compile(r"\bhow many\b.*\b(present|attended|came|showed up)\b", re.I), "get_present_count"),
    (re.compile(r"\bhow many\b.*\b(absent|missing)\b", re.I), "get_absent_count"),
    (re.compile(r"\bwho\b.*\b(absent|missing)\b|\bwho\b.*\b(?:didn'?t|hasn'?t|hadn'?t)\b", re.I), "get_absent_students"),
    (re.compile(r"\bwho\b.*\b(present|attended|came|showed up)\b", re.I), "get_present_students"),
]


MULTI_INTENT_WORDS = re.compile(
    r"\b(?:including|also|as well as|along with)\b",
    re.I,
)

# "and" is a multi-intent signal only when it does NOT appear inside a
# "between X and Y" date-range phrase. We handle this in _resolve_student by
# checking "between" range patterns FIRST (before the multi-intent guard).
_STANDALONE_AND = re.compile(r"\band\b", re.I)
_BETWEEN_AND = re.compile(r"\bbetween\b.+?\band\b", re.I)

RELATIVE_DATE_ARITHMETIC = re.compile(
    r"\bdays?\s+(?:before|after)\b",
    re.I,
)


def _resolve_date(question):
    # Multi-intent / compound check
    if MULTI_INTENT_WORDS.search(question) or question.count(",") >= 2:
        return None

    # Relative date arithmetic ("day/days before/after") -> hand off to LLM high
    if RELATIVE_DATE_ARITHMETIC.search(question):
        return None

    fn = _single_match(_DATE_PATTERNS, question)
    if fn is None:
        return None

    iso, matched = extract_date(question)
    if matched > 1:
        return None  # ambiguous multi-date question — let the LLM sort it out

    return {"function": fn, "args": {"date": iso or "today"}}


# ---------------------------------------------------------------------
# STUDENT category
# ---------------------------------------------------------------------
# Exactly six functions:
#   get_student_status              Check whether present or absent on one specific date (date required)
#   get_student_attendance          Get overall attendance / percentage
#   get_student_absences            Get last 5 absence dates
#   get_student_presences           Get last 5 presence dates
#   get_student_last_attendance     Get attendance status for yesterday
#   get_student_attendance_history  Get attendance records from date through to_date

_STUDENT_STATUS_TRIGGERS = re.compile(
    r"\b(?:present|absent|missing|there|here|in class|come to class|came to class"
    r"|attend(?:ed)?|show(?:ed)? up|make it|made it|check(?:ed)? in"
    r"|arriv(?:e|ed|al)|scan(?:ned)?)\b",
    re.I,
)

_STUDENT_ATTENDANCE_TRIGGERS = re.compile(
    r"\b(?:percentage|attendance rate|overall attendance|overall attendance record"
    r"|semester attendance|doing attendance-wise|attendance-wise|overall)\b|%"
    r"|\bhow many (?:total )?classes\b.*\b(?:attended|had)\b"
    r"|\bhow is\b.*\bdoing attendance\b"
    r"|\bhow has\b.*\battendance been\b"
    r"|\bwhat does\b.*\battendance look like overall\b"
    r"|\bwhat percentage\b|\bhow many classes has\b",
    re.I,
)

_STUDENT_ABSENCES_TRIGGERS = re.compile(
    # "absent" / "absence" in any form
    r"\babsences?\b|\babsence dates?\b"
    # "when/which dates was X absent"
    r"|\bwhen\b.*\b(?:absent|missed)\b"
    r"|\bwhich dates\b.*\babsent\b"
    r"|\bwhich days\b.*\b(?:absent|missing|miss)\b"
    # "what dates was X missing"
    r"|\bwhat dates?\b.*\b(?:absent|missing|missed)\b"
    # "how many ... missed/absent"
    r"|\bhow many (?:classes|times|days)\b.*\b(?:missed|miss|been absent|absent)\b"
    # "last N absences / recent absences"
    r"|\brecent absences?\b"
    r"|\b(?:last|past|previous)\s+(?:\d+|five|four|three|two|one)\s+(?:days?\s+of\s+)?absences?\b"
    r"|\bdays?\s+of\s+absences?\b"
    # "classes/dates did X miss recently" / "when has X been absent"
    r"|\bclasses?\b.*\b(?:miss|missed)\b.*\brecently\b"
    r"|\b(?:miss|missed)\b.*\brecently\b"
    r"|\bwhen has\b.*\b(?:been absent|absent)\b"
    # "absence history"
    r"|\babsence history\b",
    re.I,
)

_STUDENT_PRESENCES_TRIGGERS = re.compile(
    # core
    r"\bpresences?\b|\bpresence dates?\b"
    # "when was X present/attended/came"
    r"|\bwhen was\b.*\b(?:present|attended|came)\b"
    r"|\bwhen did\b.*\b(?:attend|come)\b"
    # "which days did X attend" / "which days was X present"
    r"|\bwhich days\b.*\b(?:attend|attended|came|present)\b"
    # recent presence phrasing
    r"|\brecent presences?\b|\brecent presence dates?\b"
    # "recent attendance dates" / "attendance dates" / "days attended"
    r"|\brecent attendance dates?\b|\battendance dates?\b|\bdays?\s+attended\b"
    # "on which dates was X in class/attended/came"
    r"|\bon which dates?\b.*\b(?:in class|attended|came|present)\b"
    # "classes did X attend recently"
    r"|\bclasses?\b.*\b(?:attend|attended)\b.*\brecently\b"
    r"|\b(?:attend|attended|came|present)\b.*\brecently\b"
    # "in class recently" / "recently in class"
    r"|\bin class\b.*\brecently\b|\brecently\b.*\bin class\b"
    # "last five days present" / "last N days present"
    r"|\b(?:last|past|previous)\s+(?:\d+|five|four|three|two|one)\s+days?\s+(?:present|in class|came|attended)\b"
    # "most recent days in class" / "most recent class days"
    r"|\bmost recent days?\b.*\b(?:in class|attended|came|present)\b"
    r"|\bmost recent\b.*\bdays?\b.*\bin class\b",
    re.I,
)

# yesterday — the word "yesterday" is the sole signal; detected before all others
_STUDENT_YESTERDAY_TRIGGERS = re.compile(r"\byesterday\b", re.I)

_STUDENT_LAST_ATTENDANCE_TRIGGERS = re.compile(
    r"\blast (?:class|attend\w*|present|came|checked in)\b"
    r"|\bwhen did\b.*\blast (?:attend|come|present)\b"
    r"|\bwhen was\b.*\blast (?:present|in class|here)\b"
    r"|\bmost recent (?:attendance|class|date)\b|\blast attendance\b",
    re.I,
)

_STUDENT_HISTORY_TRIGGERS = re.compile(
    r"\bhistory\b|\brecords?\b|\bsince\b|\bbetween\b|\bfrom\b.*\b(?:to|through|until)\b"
    r"|\b(?:last|previous|past)\s+(?:5|five)\s+(?:classes|attendance records|records|days)\b",
    re.I,
)

# Range patterns compiled at module level (avoids recompile on every call)
_STUDENT_ONWARD_PAT = re.compile(r"\bfrom\s+(?P<d1>.+?)\s+onward\b", re.I)
_STUDENT_RANGE_PAT = re.compile(
    r"(?:from|between)\s+(?P<d1>.+?)\s+(?:to|through|until|and)\s+(?P<d2>.+)",
    re.I,
)
_STUDENT_SINCE_PAT = re.compile(r"\bsince\s+(?P<d1>.+)", re.I)


def _resolve_student(question):
    student = extract_student(question)
    if student is None:
        return None

    # Relative date arithmetic ("day/days before/after") -> hand off to LLM high
    if RELATIVE_DATE_ARITHMETIC.search(question):
        return None

    # ---- Date range patterns checked FIRST ----
    # "between X and Y" contains "and" which would look multi-intent — handle it before
    # the multi-intent guard so range queries are never incorrectly blocked.

    m_onward = _STUDENT_ONWARD_PAT.search(question)
    if m_onward:
        d1_iso, _ = extract_date(m_onward.group("d1"))
        if d1_iso:
            return {
                "function": "get_student_attendance_history",
                "args": {"student": student, "date": d1_iso, "to_date": "today"},
            }
        return None

    m_range = _STUDENT_RANGE_PAT.search(question)
    if m_range:
        d1_iso, _ = extract_date(m_range.group("d1"))
        d2_iso, _ = extract_date(m_range.group("d2"))
        if d1_iso and d2_iso:
            return {
                "function": "get_student_attendance_history",
                "args": {"student": student, "date": d1_iso, "to_date": d2_iso},
            }
        return None  # can't parse cleanly -> LLM

    m_since = _STUDENT_SINCE_PAT.search(question)
    if m_since:
        d1_iso, _ = extract_date(m_since.group("d1"))
        if d1_iso:
            return {
                "function": "get_student_attendance_history",
                "args": {"student": student, "date": d1_iso},
            }
        return None

    # ---- Multi-intent / multi-clause check (after range detection) ----
    if MULTI_INTENT_WORDS.search(question) or question.count(",") >= 2:
        return None

    iso, n_dates = extract_date(question)

    # ---- PRIORITY ORDER (high to low) ----

    # 1. Yesterday — must beat presences/absences/status because many
    #    "attend/present/absent yesterday" questions would also match those.
    if _STUDENT_YESTERDAY_TRIGGERS.search(question):
        return {"function": "get_student_last_attendance", "args": {"student": student}}

    # 2. Absence history — beats history trigger for explicit absence phrasing
    if _STUDENT_ABSENCES_TRIGGERS.search(question) and n_dates == 0:
        return {"function": "get_student_absences", "args": {"student": student}}

    # 3. Presence history — beats history trigger for explicit presence phrasing
    if _STUDENT_PRESENCES_TRIGGERS.search(question) and n_dates == 0:
        return {"function": "get_student_presences", "args": {"student": student}}

    # 4. Overall attendance
    if _STUDENT_ATTENDANCE_TRIGGERS.search(question) and n_dates == 0:
        return {"function": "get_student_attendance", "args": {"student": student}}

    # 5. Status on a specific date
    if _STUDENT_STATUS_TRIGGERS.search(question) and n_dates == 1 and iso:
        return {"function": "get_student_status", "args": {"student": student, "date": iso}}

    # 6. Last attendance (non-yesterday "last class" phrasing)
    if _STUDENT_LAST_ATTENDANCE_TRIGGERS.search(question):
        return {"function": "get_student_last_attendance", "args": {"student": student}}

    # 7. History with date keyword (records, history, last 5 classes)
    if _STUDENT_HISTORY_TRIGGERS.search(question):
        if re.search(r"\b(?:last|previous|past)\s+(?:5|five)\s+(?:classes|attendance records|records|days)\b", question, re.I):
            if len(data.CLASS_DAYS) >= 5:
                return {"function": "get_student_attendance_history", "args": {
                    "student": student, "date": data.CLASS_DAYS[-5], "to_date": data.CLASS_DAYS[-1]
                }}
        if iso:
            return {"function": "get_student_attendance_history", "args": {"student": student, "date": iso}}
        return None

    # 8. Bare fallback: "What is Rocky's attendance?" -> get_student_attendance
    if re.search(r"\battendance\b", question, re.I) and n_dates == 0:
        return {"function": "get_student_attendance", "args": {"student": student}}

    return None



# ---------------------------------------------------------------------
# THRESHOLD category
# ---------------------------------------------------------------------

_RANK_WORDS = re.compile(
    r"\brank(?:ing|ings)?\b|\bleaderboard\b|\bleader(?:s)?\b|\bstanding(?:s)?\b|\border (?:of|by) attendance\b|\bin order\b|"
    r"\blist (?:everyone|all|the students) in order\b|\bpunctuality wise\b|\battendance order\b", re.I)
_TOPBOTTOM_WORDS = re.compile(r"\b(top|bottom|best|worst|highest|lowest|strongest|poorest|most consistent|other end)\b", re.I)
_EXACT_WORDS = re.compile(
    r"\b(?:exactly|precisely|strictly at|just at)\b|"
    r"\b(?:who is|who's|students?)\s+at\s+(?:the\s+)?\d+|"
    r"\b(?:who has|with)\s+\d+\s*%\s*(?:attendance)?\b|"
    r"\bwho (?:is|are) \d+\s*%\b", re.I)
_BOTTOM_WORDS = re.compile(r"\b(bottom|worst|lowest|poorest|other end|struggling|need(?: the most)? improvement)\b", re.I)
_BELOW_WORDS = re.compile(r"\b(below|under|less than|failing|falling short|short of|hasn'?t made it|hasn'?t reached|hasn'?t cleared|struggling|worried|at risk|poor attendance|low attendance|attendance is low)\b", re.I)
_ABOVE_WORDS = re.compile(r"\b(above|over|more than|greater than|higher than|at least|cleared|crossed|made it to|reached|good attendance|high attendance|healthy attendance)\b", re.I)
_THRESHOLD_WORDS = re.compile(
    r"\b(below|under|less than|above|over|more than|greater than|higher than|at least|failing|falling short|short of|cleared|crossed|good attendance|poor attendance|low attendance|high attendance|healthy attendance|struggling|worried|at risk)\b", re.I)


def _resolve_threshold(question):
    if _RANK_WORDS.search(question):
        return {"function": "rank_students_by_attendance", "args": {}}

    is_topbottom = bool(_TOPBOTTOM_WORDS.search(question))
    is_threshold = bool(_THRESHOLD_WORDS.search(question))
    is_exact = bool(_EXACT_WORDS.search(question))

    if is_topbottom and is_threshold:
        return None  # compound, e.g. "top students below 75%" — let the LLM sort it out

    if is_topbottom:
        fn = "get_bottom_students" if _BOTTOM_WORDS.search(question) else "get_top_students"
        n = extract_number(question)
        return {"function": fn, "args": {"limit": n} if n is not None else {}}

    if is_exact:
        n = extract_number(question)
        return {"function": "get_students_at_threshold", "args": {"threshold": n} if n is not None else {"threshold": 100}}

    if _BELOW_WORDS.search(question):
        n = extract_number(question)
        return {"function": "get_students_below_threshold", "args": {"threshold": n} if n is not None else {"threshold": 75}}

    if _ABOVE_WORDS.search(question):
        n = extract_number(question)
        return {"function": "get_students_above_threshold", "args": {"threshold": n} if n is not None else {"threshold": 75}}

    n = extract_number(question)
    if n is not None and ("%" in question or "percent" in question.lower() or " at " in question.lower()):
        return {"function": "get_students_at_threshold", "args": {"threshold": n}}

    return None


# ---------------------------------------------------------------------
# PUNCTUALITY category
# ---------------------------------------------------------------------

_PUNCTUALITY_PATTERNS = [
    (re.compile(r"\bmost punctual\b|\bleast punctual\b|\brank\b.*\bpunctual", re.I),
     "rank_students_by_punctuality"),
    (re.compile(r"\bearliest\b|\blatest\b|\baverage\b.*\barriv", re.I), "get_arrival_statistics"),
    (re.compile(r"\b(?:late|lateness|tardy)\b", re.I), "get_late_students"),
]


def _resolve_punctuality(question):
    fn = _single_match(_PUNCTUALITY_PATTERNS, question)
    if fn is None:
        return None
    if fn == "rank_students_by_punctuality":
        return {"function": fn, "args": {}}

    iso, matched = extract_date(question)
    if matched > 1:
        return None
    return {"function": fn, "args": {"date": iso or "today"}}


# ---------------------------------------------------------------------
# TRENDS category
# ---------------------------------------------------------------------

_TRENDS_PATTERNS = [
    (re.compile(r"\bwhich day\b|\bday of (?:the )?week\b|\b(?:mondays|tuesdays|wednesdays|thursdays|fridays)\b", re.I),
     "get_day_of_week_patterns"),
    (re.compile(r"\btrend\b|\bimprov|\bdeclin|\bgetting (?:better|worse)\b", re.I), "get_attendance_trend"),
    (re.compile(r"\bclass average\b|\bstatistics\b|\bsummar", re.I), "get_class_statistics"),
]


def _resolve_trends(question):
    fn = _single_match(_TRENDS_PATTERNS, question)
    if fn is None:
        return None
    if fn == "get_attendance_trend":
        n = extract_number(question)
        return {"function": fn, "args": {"period": n} if n is not None else {}}
    return {"function": fn, "args": {}}


# ---------------------------------------------------------------------
# SIMULATION category
# ---------------------------------------------------------------------

_SIMULATION_CALC_MAX_PAT = re.compile(
    r"\b(?:can|could|afford)\b.*\b(?:miss|skip|absent|absences|have)\b"
    r"|\b(?:miss|skip|absent|absences)\b.*\b(?:before|while|and still|remain|maintain|stay)\b"
    r"|\b(?:falling|dropping|going)\s+below\b"
    r"|\bcan\s+(?:I|he|she|they|[A-Za-z]+)\s+(?:miss|skip|afford|have)\b",
    re.I
)

_SIMULATION_CALC_REQ_PAT = re.compile(
    r"\b(?:need|needs|must|needed|would need)\b.*\b(?:attend|reach|get to|for|to)\b"
    r"|\bhow many\b.*\b(?:need|needs|must)\b"
    r"|\bto reach\b|\bto get (?:back )?to\b",
    re.I
)

_SIMULATION_SIM_PAT = re.compile(
    r"\b(?:simulat\w*|what if|what happens|would happen|if\b|after\s+(?:missing|attending|skipping)|how would\b.*\bchange)\b",
    re.I
)

def _extract_simulation_counts(question):
    future_absent = 0
    future_present = 0

    m_abs = re.search(
        r"(?:miss|misses|missing|missed|skip|skips|skipped|absent|absences)\w*\s+(?:for\s+)?(\d+)",
        question, re.I
    )
    if not m_abs:
        m_abs = re.search(
            r"(\d+)\s*(?:more\s+)?(?:class|classes|absences|days?)?\s*(?:missed|absent)",
            question, re.I
        )
    if not m_abs and re.search(
        r"\b(?:miss|misses|missing|missed|skip|skips|skipped|absent|absences)\b",
        question, re.I
    ):
        m_abs = re.search(r"(\d+)\s*(?:more\s+)?(?:class|classes|absences|days?)", question, re.I)

    if m_abs:
        future_absent = int(m_abs.group(1))

    m_pres = re.search(
        r"(?:attend|attends|attended|attending|present)\w*\s+(?:for\s+)?(\d+)",
        question, re.I
    )
    if not m_pres:
        m_pres = re.search(
            r"(\d+)\s*(?:more\s+)?(?:class|classes|days?)?\s*(?:attended|present)",
            question, re.I
        )

    if m_pres:
        future_present = int(m_pres.group(1))

    return future_absent, future_present


def _resolve_simulation(question):
    student = extract_student(question)
    if student is None:
        return None  # All simulation functions require a valid student

    # 1. Maximum absences queries (calculate_maximum_absences)
    if _SIMULATION_CALC_MAX_PAT.search(question):
        num = extract_number(question)
        target = num if num is not None else 75
        return {
            "function": "calculate_maximum_absences",
            "args": {"student": student, "target_percentage": target}
        }

    # 2. Required classes queries (calculate_required_classes)
    if _SIMULATION_CALC_REQ_PAT.search(question):
        num = extract_number(question)
        target = num if num is not None else 75
        return {
            "function": "calculate_required_classes",
            "args": {"student": student, "target_percentage": target}
        }

    # 3. What-if hypotheticals (simulate_attendance)
    if _SIMULATION_SIM_PAT.search(question) or re.search(
        r"\b(?:miss|attend|skip|absent)\b", question, re.I
    ):
        fa, fp = _extract_simulation_counts(question)
        return {
            "function": "simulate_attendance",
            "args": {"student": student, "future_absent": fa, "future_present": fp}
        }

    return None


# ---------------------------------------------------------------------
# HARDWARE category
# ---------------------------------------------------------------------

HEX_UID = re.compile(r"\b[0-9A-Fa-f]{8}\b")


def extract_rfid(question):
    m = HEX_UID.search(question)
    return m.group(0).upper() if m else None


_HARDWARE_PATTERNS = [
    (re.compile(r"\b(?:device|reader|gateway|system)\b.*\b(?:status|online|offline)\b|\bsystem status\b", re.I),
     "get_device_status"),
    (re.compile(
        r"\b(?:who\s+)?scanned\s+last\b|"
        r"\b(?:who\s+)?(?:came|arrived|checked\s*in)\s+last\b|"
        r"\b(?:last|latest)\s+(?:scan|check[- ]?in|student\s+to\s+scan|person\s+to\s+scan|arrival|entry)\b|"
        r"\bwho\s+(?:just|last|recently)\s+(?:came|arrived|scanned|checked\s*in|tapped)\b|"
        r"\bwhat(?:\s+is|\s+was)?\s+the\s+last\s+scan\b",
        re.I),
     "get_last_scan"),
    (re.compile(r"\bunknown\b|\bunregistered\b|\binvalid scan", re.I), "get_unknown_rfid_scans"),
    (re.compile(r"\bcard\b|\brfid\b|\buid\b", re.I), "find_student_by_rfid"),
]


def _resolve_hardware(question):
    student = extract_student(question)
    rfid = extract_rfid(question)
    if student and re.search(r"\b(?:rfid|card|uid)\b", question, re.I):
        return {"function": "find_rfid_by_student", "args": {"student": student}}

    fn = _single_match(_HARDWARE_PATTERNS, question)
    if fn is None:
        return None

    if fn == "find_student_by_rfid":
        if rfid is None:
            return None  # asked about a card but no actual hex ID present
        return {"function": fn, "args": {"rfid": rfid}}

    if fn == "get_unknown_rfid_scans":
        iso, matched = extract_date(question)
        if matched > 1:
            return None
        return {"function": fn, "args": {"date": iso or "today"}}

    return {"function": fn, "args": {}}


# ---------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------

_HANDLERS = {
    "DATE": _resolve_date,
    "STUDENT": _resolve_student,
    "THRESHOLD": _resolve_threshold,
    "PUNCTUALITY": _resolve_punctuality,
    "TRENDS": _resolve_trends,
    "SIMULATION": _resolve_simulation,
    "HARDWARE": _resolve_hardware,
}


def try_fast_path(question, category):
    """Returns {"function": name, "args": {...}} or None. Never raises —
    a failed/uncertain match is just a None, same as no fast pattern
    existing at all, so callers always have a uniform fallback story."""
    handler = _HANDLERS.get(category)
    if handler is None:
        return None
    try:
        return handler(question)
    except Exception:
        return None
