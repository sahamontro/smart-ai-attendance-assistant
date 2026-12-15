"""The pipeline:

    question -> router.classify()   category, free unless a tie needs an LLM
             -> intents.py          regex fast path for canonical questions
                                     in any wired category: function + args,
                                     zero LLM calls, falls through on a miss
             -> category prompt     (fast-path miss only) Qwen picks
                                     function(s) + args, 1 LLM call
             -> tools.call()        real data, validated (student/date checks)
             -> templates.answer()  deterministic phrasing, always — there
                                     is no second (phrasing) LLM call anymore

Cutting the phrasing call was the actual latency win: every slow-path
question used to pay for two sequential model round trips, now it's one.

All 7 categories (DATE, STUDENT, THRESHOLD, PUNCTUALITY, TRENDS,
SIMULATION, HARDWARE) are wired to execute for real — see
router.WIRED_CATEGORIES. Run Ollama before using this for anything the
fast path doesn't catch; without it, only fast-path questions still
answer for real.
"""
import sys

import llm
import router
import templates

USE_LLM = True          # flipped off automatically if Ollama isn't reachable


# ---------- pipeline -------------------------------------------------------

def ask(question):
    """Runs the router pipeline end to end and returns a spoken-style answer."""
    result = router.ask(question, use_llm=USE_LLM)

    # unrelated question: router already produced (or tried to produce)
    # a plain answer, with a caveat added if it looked like a calculation.
    if result.get("category") is None:
        answer = result.get("plain_answer")
        if answer is None:
            answer = (f"This assistant needs the {llm.MODEL} model (via Ollama) running "
                       "to answer questions — please start Ollama and try again.")
        return {"answer": answer, "category": None, "how": result.get("how"),
                "results": []}

    # defensive fallback only — every category classify() can return is
    # wired now; this only fires if a category is ever added without
    # also wiring it in router.ask()
    if result.get("category") not in router.WIRED_CATEGORIES:
        return {"answer": result.get("message", f"Category: {result.get('category')}"),
                "category": result["category"], "how": result.get("how"), "results": []}

    # LLM disabled entirely: classification alone can't produce an answer,
    # because extracting the function and its arguments always needs Qwen
    # (unless the fast path already handled it, in which case there would
    # be results here and we'd never reach this branch).
    if not result.get("results") and "note" in result:
        return {"answer": (f"This assistant needs the {llm.MODEL} model (via Ollama) running "
                           "to answer questions — please start Ollama and try again."),
                "category": result["category"], "how": result.get("how"), "results": []}

    if not result.get("results"):
        return {"answer": result.get("error", "Couldn't produce an answer."),
                "category": result["category"], "how": result.get("how"), "results": []}

    # One or more functions ran — phrase them all. No LLM call here at
    # all: templates.py deterministically turns the already-verified data
    # into the answer sentence, every time, fast-path or slow-path alike.
    text = templates.answer(result["results"])

    return {"answer": text, "category": result["category"],
            "how": result.get("how"), "results": result["results"]}


DEMO = [
    "Who is absent today?",
    "How many students are present?",
    "What's Rocky's attendance?",
    "Is Tanya present today?",
    "Who is below 75%?",
    "Who was late today?",
    "How many classes does Rocky need to attend to reach 75 %?",
    "What happens if Arjun misses 3 more classes?",
    "Top 3 students",
    "What time did Priya arrive today?",
    "When was Arjun absent?",
    "When was Rocky present?",
    "Was Rocky present yesterday?",
    "Did Nisha come to the last class?",
    "Show Rocky's attendance since 2026-09-10.",
    "Is Dev late today?",
    "Whose card is DEADBEEF?",
    "What is Sayan's RFID?",
    "Who scanned last?",
    "What is the last scan?",
    "Who just came?",
    "Is attendance improving?",
    "Which day has the most absences?",
    "Give me today's attendance report.",
    "Who is the attendance king?",
    "Show me the Matrix.",
    "What is the capital of India?",
]


def main():
    global USE_LLM
    USE_LLM = "--no-llm" not in sys.argv and llm.available()
    print(f"{llm.MODEL}: {'connected' if USE_LLM else 'OFFLINE'}")
    if not USE_LLM:
        print(f"Warning: without {llm.MODEL} running, only fast-path questions "
              "(intents.py) can still get a real answer — anything that needs "
              "the model will report it's unavailable.")
    print("-" * 60)

    if "--demo" in sys.argv:
        for q in DEMO:
            r = ask(q)
            print(f"\n> {q}\n  [category: {r['category']}  how: {r['how']}]"
                  f"\n  {r['answer']}")
        return

    print("Ask about attendance. Ctrl-C or 'quit' to exit.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue
        r = ask(q)
        if "--debug" in sys.argv:
            print(f"  [category: {r['category']}  how: {r['how']}]")
            for item in r["results"]:
                print(f"    {item['function']}({item['args']}) -> {item['data']}")
        print(f"  {r['answer']}\n")


if __name__ == "__main__":
    main()