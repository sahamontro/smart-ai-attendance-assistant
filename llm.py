"""
Talks to Qwen2.5 directly through Ollama's /api/generate HTTP endpoint.

No Python `ollama` package is required.

One job: function-selection.
Category prompt + question -> Qwen picks function(s) + args.

The final answer is phrased by templates.py, so there is only one
LLM round trip instead of separate routing + phrasing calls.
"""

import json
import urllib.error
import urllib.request

from tools import TOOLS


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:1.5b-instruct"

# How long Ollama keeps the model loaded in memory after a call.
# Keeping it warm avoids paying the model-load cost on every request.
KEEP_ALIVE = "30m"

# HTTP timeout. This replaces the timeout that was previously supplied
# to ollama.Client().
TIMEOUT = 120


def _generate(prompt, max_tokens=200):
    """
    Send a prompt directly to Ollama's /api/generate endpoint.

    This is equivalent to the part of ollama.Client().generate() that
    this application actually needs.
    """
    body = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": 0.2,
            "num_predict": max_tokens,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
        payload = json.loads(response.read().decode("utf-8"))

    return payload.get("response", "").strip()


def available():
    """
    Return True if Ollama is reachable and the configured model works.
    """
    try:
        _generate("hi", max_tokens=1)
        return True
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
    ):
        return False


_TOOL_LIST = "\n".join(f"- {name}" for name in TOOLS)


ROUTER_PROMPT = f"""You convert a question about a class attendance database into ONE function call.

Available functions:
{_TOOL_LIST}

Common arguments:
student (a name),
date ("today"/"yesterday"/"YYYY-MM-DD"),
threshold (number),
limit (number),
target_percentage (number),
rfid (hex string).

Reply with ONLY a JSON object, no markdown, no explanation:
{{"function": "<name>", "args": {{}}}}

If no function fits:
{{"function": null, "args": {{}}}}

Question: """


def route(question):
    """
    LLM fallback when no regex rule matched.

    Returns:
        (function_name, args_dict)
        or None if routing fails.

    The function name is validated against TOOLS so the LLM can never
    cause an unknown function to be executed.
    """
    try:
        raw = _generate(
            ROUTER_PROMPT + question,
            max_tokens=120,
        )
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
    ):
        return None

    # Be tolerant if Qwen ignores the "no markdown" instruction.
    raw = (
        raw
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )

    # Extract the JSON object even if the model accidentally adds text.
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None

    fn = obj.get("function")

    # Critical guard rail.
    if fn not in TOOLS:
        return None

    args = obj.get("args") or {}

    if not isinstance(args, dict):
        args = {}

    return fn, args