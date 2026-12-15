"""Stage 1 of the pipeline: pick a category, then a function.

    question
        ↓  classify()         cheap keywords, no model (LLM only on a
                               genuine tie or when nothing matched at all)
    category ("DATE", "STUDENT", ... — see WIRED_CATEGORIES for all 7)
        ↓  intents.try_fast_path()   pure regex — function + args, or None
        ↓  (on a miss) prompts.PROMPTS[category] + question
    Qwen2.5 -> {'functions': [...], <args>}  (DATE uses its own 'requests'
                                               list instead — see ask())
        ↓  tools.call()
    real results

Picking a CATEGORY is a much easier job than picking one of 32+ functions,
because categories have distinctive vocabulary. "late", "rfid", "below 75%"
and "if he misses" each belong to exactly one category, and a handful of
keywords catches them. Only genuinely ambiguous questions cost an LLM call
here — and even those that need one only ever cost the ONE function-
selection call; phrasing the result is templates.py's job now, not an LLM
call at all (see llm.py's docstring).
"""
import ast
import inspect
import json
import re

import data
import intents
import llm
import prompts
import tools

NAMES = sorted(data.STUDENTS, key=len, reverse=True)
HAS_NAME = re.compile(r"\b(" + "|".join(NAMES) + r")\b", re.I)

MONTH_NAMES = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Sept|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

DATE_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b(?:today|yesterday)\b",
    rf"\b(?:{MONTH_NAMES})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?\b",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{MONTH_NAMES})(?:\s*,?\s*\d{{4}})?\b",
    r"\b(?:on|for)\s+(?:last\s+|this\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
]
HAS_DATE = re.compile("|".join(DATE_PATTERNS), re.I)

# (regex, weight). 3 = decisive, 2 = strong, 1 = supporting.
SIGNALS = {
    "SIMULATION": [
        (r"\bwhat (?:happens|would happen) if\b", 12),
        (r"\bif (?:he|she|they|[A-Za-z]+) (?:miss|misses|missed|skip|skips|skipped|attend|attends|attended)", 12),
        (r"\bhow many\b.*\b(?:need|needs|must|would need)\b", 15),
        (r"\bhow many\b.*\b(?:can|could)\b.*\b(?:miss|skip|afford|have)\b", 15),
        (r"\bcan\b.*\b(?:miss|skip|afford|have)\b", 12),
        (r"\babsences?\b.*\b(?:can|could|afford)\b", 12),
        (r"\bneed(?:s)?\s+(?:to\s+)?(?:attend|reach|get to|for)\b", 12),
        (r"\bto reach\b|\bto get (?:back )?(?:to|above)\b", 12),
        (r"\bbefore (?:falling|dropping|going)\s+below\b", 12),
        (r"\bwhile (?:staying|remaining|maintaining|keeping)\b", 12),
        (r"\bsimulat\w*\b|\bwhat[- ]if\b", 12),
        (r"\bafter (?:missing|attending|skipping)\b", 12),
        (r"\bhow would\b.*\battendance (?:change|improve)\b", 12),
    ],
    "HARDWARE": [
        (r"\b[0-9A-F]{8}\b", 3),
        (r"\brfid\b|\bcard\b|\buid\b", 2),
        (r"\b(?:who )?(?:scanned|came|arrived|checked in)\s+last\b|\b(?:last|latest)\s+(?:scan|check[- ]?in|arrival|entry)\b", 6),
        (r"\bwho (?:just|last|recently)\s+(?:came|arrived|scanned|checked in|tapped)\b", 6),
        (r"\b(?:last|latest)\s+(?:student|person)\s+to\s+scan\b", 6),
        (r"\bwhat (?:is|was) the (?:last|latest) scan\b", 6),
        (r"\bunknown|\bunregistered|\binvalid scan", 3),
        (r"\bdevice\b|\bonline\b|\bsystem status\b|\bsync(?:ed|hroni)", 3),
        (r"\besp32\b|\breader\b|\bfirebase\b|\bsheets?\b", 2),
    ],
    "PUNCTUALITY": [
        (r"\blate\b|\blateness\b|\btardy\b", 3),
        (r"\bpunctual", 3),
        (r"\barriv(?:e|ed|al)\b|\bcheck(?:ed)?[- ]in time\b", 2),
        (r"\bearliest\b|\blatest\b(?! scan)", 2),
        (r"\bafter \d{1,2}\s*(?:am|pm|:\d{2})", 3),
        (r"\bwhat time\b", 2),
    ],
    "THRESHOLD": [
        (r"\bbelow\b|\bunder\b|\babove\b|\bover\b|\bless than\b|\bmore than\b|\bhigher than\b|\bgreater than\b", 4),
        (r"\b(?:below|under|above|over|less than|more than|higher than|greater than|at least|at|exactly)\s+\d+\s*%?", 6),
        (r"\b(?:cross(?:ed)?|clear(?:ed)?|made it to|reach(?:ed)?)\s+(?:the\s+)?\d+\s*%?", 6),
        (r"\b(?:falling short|short of)\s+(?:the\s+)?\d+\s*%?", 6),
        (r"\b(?:who (?:has|is|are|got)|students? with)\s+\d+\s*%", 5),
        (r"\b\d+\s*%\s*attendance\b", 5),
        (r"\b(?:exactly|precisely|strictly at|just at)\b", 4),
        (r"\b\d+\s*%\s*(?:attendance)?\b", 3),
        (r"\btop\b|\bbottom\b|\bbest\b|\bworst\b|\bhighest\b|\blowest\b|\bstrongest\b|\bpoorest\b|\bmost consistent\b|\bother end\b", 4),
        (r"\brank(?:ing|ings)?\b|\bleaderboard\b|\bleader(?:s)?\b|\bstanding(?:s)?\b|\btable\b|\border\b", 4),
        (r"\bpunctuality wise\b|\battendance and punctuality\b|\battendance-wise\b", 4),
        (r"\blow attendance\b|\bpoor attendance\b|\bgood attendance\b|\bhigh attendance\b|\bhealthy attendance\b|\battendance is low\b|\beligib", 5),
        (r"\bbetween \d+\s*%?\s+and \d+\s*%?\b", 10),
        (r"\b(?:struggling|worried|at risk)\b", 5),
        (r"\b(?:required attendance|attendance requirement|maintain(?:ing|ed)?\s+(?:the\s+)?(?:required\s+)?attendance)\b", 5),
        (r"\bneed(?:s)?\s+(?:to improve|the most improvement)\b", 6),
        (r"\bmaintain\s+\d+\s*%", 5),
        (r"\bminimum\b|\brequirement\b|\bshort of\b", 3),
    ],
    "TRENDS": [
        (r"\btrend\b|\bimprov|\bdeclin|\bgetting (?:better|worse)\b", 3),
        (r"\bclass average\b|\bstatistics\b|\bsummar(?:y|ies)?\b|\boverall performance\b", 3),
        (r"\bwhich day\b|\bday of (?:the )?week\b", 3),
        (r"\b(?:mondays|tuesdays|wednesdays|thursdays|fridays)\b", 3),
        (r"\b(?:monday|tuesday|wednesday|thursday|friday)s?\b.*\b(?:usually|always|generally|pattern|most|tend)\b", 3),
        (r"\b(?:usually|always|generally|tend to)\b.*\b(?:monday|tuesday|wednesday|thursday|friday)s?\b", 3),
        (r"\bcompared? (?:to|with)\b|vs \blast month\b|\blast month\b vs|\bover time\b", 2),
        (r"\bpattern\b", 2),
    ],
    "DATE": [
        # Direct who was present/absent across the class
        (r"\bwho (?:is|are|was|were)?\s*(?:present|absent|here|missing)\b", 3),
        (r"\bwho (?:came|attended|checked in|showed up|turned up)\b", 3),
        (r"\bwho (?:didn'?t|did not)\s+(?:come|attend|show up|turn up)\b", 3),
        (r"\bwho (?:didn'?t|did not|hasn'?t|hadn'?t)\b", 2),
        (r"\bwho were they\b|\blist (?:their )?names\b", 2),

        # Absentees / presence / counts
        (r"\babsentees?\b|\battendees?\b", 3),
        (r"\b(?:present|absent)\s+students?\b", 3),
        (r"\bhow many\b.*\b(?:present|absent|attended|came|missing|showed up)\b", 3),
        (r"\b(?:number|count)\s+(?:of\s+students\s+)?(?:present|absent)\b", 3),
        (r"\b(?:present|absent)\s+count\b", 3),

        # Class rates, percentages, reports, summaries, details
        (r"\bpercentages?\b|\battendance rates?\b|%", 3),
        (r"\b(?:class )?attendance\b", 2),
        (r"\breport\b|\bbriefing\b|\bdetails?\b", 2),
        (r"\b(?:everything|what happened|tell me|how was)\b.*\battendance\b", 3),

        # Conditionals & checks on a date
        (r"\bwas (?:anyone|anybody|everyone|everybody)\s+(?:absent|present|here|missing)\b", 3),
        (r"\bdid\s+(?:all|everyone|everybody|they|anyone|anybody).*\battend\b", 3),
        (r"\bwere there\b.*\b(?:absentees?|present|missing)\b", 3),

        # Comparisons and multi-date
        (r"\bwhich (?:date|day)\b.*\b(?:absent|present|absentees|fewer|more|higher|lower|better|worse)\b", 3),
        (r"\bwhich had more\b", 3),
        (r"\battendance (?:higher|lower|better|worse)\b", 3),
        (r"\bcompare\b", 2),
        (r"\bbetween\b.*\band\b", 2),
        (r"\bacross\b.*\band\b", 2),

        # Date entities themselves
        (r"\b\d{4}-\d{2}-\d{2}\b", 2),
        (r"\b(?:today|yesterday)\b", 2),
        (rf"\b(?:{MONTH_NAMES})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?\b", 2),
        (rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{MONTH_NAMES})(?:\s*,?\s*\d{{4}})?\b", 2),
        (r"\b(?:on|for)\s+(?:last\s+|this\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", 2),
    ]
}

COMPILED = {cat: [(re.compile(p, re.I), w) for p, w in sigs]
            for cat, sigs in SIGNALS.items()}

TIEBREAK_PROMPT = """Which category does this question belong to?

{a}: {a_desc}
{b}: {b_desc}

Answer with ONLY the category name, nothing else.

Question: {q}
Category:"""

DESCRIPTIONS = {
    "DATE": "who is present or absent on a day, counts, percentages, reports",
    "STUDENT": "one named student's own attendance, absences, presences, status on a date or attendance history",
    "THRESHOLD": "comparing students against a percentage, rankings, top or bottom",
    "PUNCTUALITY": "anyone being late (including a named student), lateness and arrival-time statistics",
    "TRENDS": "whether attendance is improving or declining, averages, weekday patterns",
    "SIMULATION": "hypothetical future attendance, what-if calculations",
    "HARDWARE": "RFID cards, scans and device status",
}


def score(question):
    """Returns {category: points} — no model involved."""
    q = " ".join(question.strip().split())
    out = {}
    for cat, sigs in COMPILED.items():
        out[cat] = sum(w for pattern, w in sigs if pattern.search(q))

    # Disambiguation with DATE
    has_date = bool(HAS_DATE.search(q))
    if has_date:
        # Date queries with percentages / conditions should not trigger THRESHOLD
        if out.get("THRESHOLD") and re.search(r"\battendance\b|%|\bpercentage\b|\bpresent\b|\babsent\b", q, re.I):
            out["DATE"] = out.get("DATE", 0) + 3
            out["THRESHOLD"] = 0
        # Comparing specific dates should not trigger TRENDS
        if out.get("TRENDS") and (len(HAS_DATE.findall(q)) >= 2 or re.search(r"\bcompare\b|\bwhich (?:day|date)\b|\bhigher\b|\blower\b", q, re.I)):
            out["DATE"] = out.get("DATE", 0) + 3
            out["TRENDS"] = 0

    # Named Student Routing Logic
    out["STUDENT"] = 0
    if HAS_NAME.search(q):
        out["STUDENT"] = 5
        out["DATE"] = 0  # Any query explicitly naming a student belongs to STUDENT, not class-wide DATE
        out["PUNCTUALITY"] = 0  # Student queries belong to STUDENT, not class-wide PUNCTUALITY

        # "What is Rocky's RFID / card" belongs to HARDWARE via find_rfid_by_student
        if re.search(r"\b(?:rfid|card|uid)\b", q, re.I):
            out["HARDWARE"] = max(out.get("HARDWARE", 0), 3)
            out["STUDENT"] = 0
        if out.get("SIMULATION", 0) >= 3:
            out["STUDENT"] = 0
            out["THRESHOLD"] = 0
        
    if out.get("SIMULATION", 0) >= 10:
        out["THRESHOLD"] = 0
        out["STUDENT"] = 0

    return out


def classify(question, use_llm=True):
    """Returns (category, confidence). confidence is one of:
    'high' (>=2-point decisive keyword win), 'llm' (tiebreak LLM call
    confirmed one of the two closest candidates), 'llm-fallback' (no
    keyword fired at all, LLM picked from the full category list),
    'unconfirmed' (a close call, but the tiebreak was skipped or
    inconclusive — category is just the raw top score, not confirmed),
    or 'none' (category is None: nothing matched and no LLM available,
    or the LLM said this isn't an attendance question at all).
    """
    s = score(question)
    ranked = sorted(s.items(), key=lambda kv: -kv[1])
    (top, top_score), (second, second_score) = ranked[0], ranked[1]

    if top_score == 0:
        return None, "none"
    if top_score - second_score >= 2:
        return top, "high"

    # Close call tie-breaker
    if use_llm:
        try:
            reply = llm._generate(TIEBREAK_PROMPT.format(
                a=top, a_desc=DESCRIPTIONS[top],
                b=second, b_desc=DESCRIPTIONS[second], q=question), max_tokens=8)
            for cat in (top, second):
                if cat.lower() in reply.lower():
                    return cat, "llm"
        except Exception:
            pass
    # Tiebreak was skipped (use_llm=False) or attempted and inconclusive —
    # this was never actually confirmed, so it must not carry the same
    # "high" label as a genuine >=2-point decisive win a few lines up.
    return top, "unconfirmed"


# ---------- stage 2: run the category's prompt ---------------------------

def parse_dict(raw):
    """ast.literal_eval, never eval. Model output is untrusted text."""
    if not raw:
        return None
    raw = re.sub(r"```(?:python|json)?", "", raw).replace("```", "").strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1 or start >= end:
        return None
    candidate = raw[start:end + 1]
    try:
        obj = ast.literal_eval(candidate)
        if isinstance(obj, dict):
            return obj
    except (ValueError, SyntaxError):
        pass
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        norm = re.sub(r"\btrue\b", "True", candidate, flags=re.I)
        norm = re.sub(r"\bfalse\b", "False", norm, flags=re.I)
        norm = re.sub(r"\bnull\b", "None", norm, flags=re.I)
        obj = ast.literal_eval(norm)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return None


def bind(fn_name, parsed):
    """Take only the keys this function actually accepts."""
    fn = tools.TOOLS.get(fn_name)
    if fn is None:
        return None
    params = set(inspect.signature(fn).parameters)
    return {k: v for k, v in parsed.items()
            if k in params and k not in ("functions", "function", "requests") and v not in ("", None)}


# ---------- fallback for questions unrelated to attendance ---------------

NUMERIC_PATTERN = re.compile(
    r"\d"                                   # any digit
    r"|[%+\-*/=<>]"                         # arithmetic / comparison operators
    r"|\b(?:calculate|compute|sum|total|average|percent|percentage|"
    r"ratio|divide|multiply|count)\b",      # calculation-flavoured words
    re.I,
)

DISCLAIMER = "I can only help with attendance questions and there may be some errors."

PLAIN_PROMPT = "Answer the following question naturally and concisely.\n\nQuestion: {q}\nAnswer:"


def has_numeric_content(question):
    return bool(NUMERIC_PATTERN.search(question))


def plain_fallback(question, use_llm=True):
    if not use_llm:
        return {"category": None, "how": "none", "results": [],
                "plain_answer": None,
                "note": "no category matched and LLM is disabled"}

    try:
        reply = llm._generate(PLAIN_PROMPT.format(q=question), max_tokens=200)
    except Exception as e:
        return {"category": None, "how": "none", "results": [],
                "plain_answer": None, "error": f"LLM unavailable: {e}"}

    numeric = has_numeric_content(question)
    answer = f"{DISCLAIMER} {reply}" if numeric else reply

    return {"category": None, "how": "none", "results": [],
            "numeric_flagged": numeric, "plain_answer": answer}


# ---------------------------------------------------------------------------

WIRED_CATEGORIES = {"DATE", "STUDENT", "THRESHOLD", "PUNCTUALITY", "TRENDS", "SIMULATION", "HARDWARE"}

# Every wired category except DATE shares the same prompt output shape:
# {'functions': [...], <shared args>}. DATE is the odd one out — its
# prompt returns a 'requests' list with per-item dates instead, so it
# keeps its own block below. Values here are just each prompt's
# max_tokens budget — data, not new functions.
_FUNCTIONS_SCHEMA_MAX_TOKENS = {
    "STUDENT": 150,
    "THRESHOLD": 100,
    "PUNCTUALITY": 100,
    "TRENDS": 100,
    "SIMULATION": 150,
    "HARDWARE": 100,
}


def ask(question, use_llm=True):
    category, how = classify(question, use_llm)
    if category is None:
        return plain_fallback(question, use_llm)

    if category not in WIRED_CATEGORIES:
        # Defensive fallback only — every category classify() can return
        # is wired up now. Kept in case a new category is ever added to
        # SIGNALS/DESCRIPTIONS without also wiring it here.
        return {
            "category": category,
            "how": how,
            "results": [],
            "message": f"Category: {category}"
        }

    # --- fast lane: intents.py's regex-only resolver, tried first ---
    # All the pattern-matching lives in intents.py; router.py just calls it,
    # then runs whatever it hands back through the same bind()/tools.call()
    # the slow path below already uses. A None means "not confident enough"
    # — fall straight through to the usual path, unchanged.
    fast = intents.try_fast_path(question, category)
    if fast is not None:
        args = bind(fast["function"], fast["args"])
        if args is not None:
            return {
                "category": category,
                "how": "fast-regex",
                "results": [{
                    "function": fast["function"],
                    "args": args,
                    "data": tools.call(fast["function"], args),
                }],
            }
        # fast lane picked a function bind() couldn't use — fall through

    # --- usual path (unchanged logic, just now per-category) ---
    if not use_llm:
        return {"category": category, "how": how, "results": [],
                "note": "classifier only (no model call)"}

    if category == "DATE":
        prompt = f"{prompts.PROMPTS['DATE']} \"{question}\"\n"
        try:
            raw = llm._generate(prompt, max_tokens=200)
        except Exception as e:
            return {"category": category, "how": how, "results": [],
                    "error": f"Model unavailable: {e}"}
        parsed = parse_dict(raw)
        if not parsed or "requests" not in parsed or not isinstance(parsed["requests"], list):
            return {"category": category, "how": how, "results": [],
                    "error": f"Could not parse model output: {raw[:100]}"}

        results = []
        for item in parsed["requests"]:
            if not isinstance(item, dict):
                continue
            name = item.get("function")
            if name not in prompts.ALLOWED["DATE"]:
                continue
            args = bind(name, item)
            if args is None:
                continue
            results.append({
                "function": name,
                "args": args,
                "data": tools.call(name, args)
            })

        return {"category": category, "how": how, "raw": raw,
                "parsed": parsed, "results": results}

    # Every other wired category: same {'functions': [...]} schema
    prompt = f"{prompts.PROMPTS[category]} \"{question}\"\n"
    try:
        raw = llm._generate(prompt, max_tokens=_FUNCTIONS_SCHEMA_MAX_TOKENS[category])
    except Exception as e:
        return {"category": category, "how": how, "results": [],
                "error": f"Model unavailable: {e}"}
    parsed = parse_dict(raw)
    if not parsed or "functions" not in parsed or not isinstance(parsed["functions"], list):
        return {"category": category, "how": how, "results": [],
                "error": f"Could not parse model output: {raw[:100]}"}

    results = []
    for name in parsed["functions"]:
        if name not in prompts.ALLOWED[category]:
            continue
        args = bind(name, parsed)   # shared args (student/date/threshold/etc.) filtered per function
        if args is None:
            continue
        results.append({
            "function": name,
            "args": args,
            "data": tools.call(name, args)
        })

    return {"category": category, "how": how, "raw": raw,
            "parsed": parsed, "results": results}