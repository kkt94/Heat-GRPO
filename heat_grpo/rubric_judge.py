"""LLM-judge rubric grading shared by every method.

Each (response, rubric) pair is sent to an OpenAI-compatible chat endpoint (vLLM).
The judge answers with a single token; from the top-20 log-probabilities we take

    m = log p(YES) - log p(NO),   p = sigmoid(m / JT),   JT = RUBRIC_JUDGE_TEMP (8.0)

All methods receive the same judge calls. Heat-GRPO uses the continuous p (and
recovers m), GDPO / GD2PO binarise p > 0.5, and GRPO uses the HealthBench-style
binary score of the response.

Environment variables:
    RUBRIC_JUDGE_URLS     comma-separated chat-completion URLs (round-robin)
    RUBRIC_JUDGE_MODEL    served model name (default "judge")
    RUBRIC_JUDGE_TEMP     JT (default 8.0)
    RUBRIC_JUDGE_RESP_CHARS / RUBRIC_JUDGE_CONV_CHARS
                          characters of the response / conversation shown to the judge
    RUBRIC_JUDGE_TIMEOUT, RUBRIC_JUDGE_RETRIES, RUBRIC_JUDGE_WORKERS
"""
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

JUDGE_URLS = [
    u
    for u in os.environ.get("RUBRIC_JUDGE_URLS", "http://127.0.0.1:8013/v1/chat/completions").split(",")
    if u
]
JUDGE_MODEL = os.environ.get("RUBRIC_JUDGE_MODEL", "judge")
JT = float(os.environ.get("RUBRIC_JUDGE_TEMP", "8.0"))
RESP_CHARS = int(os.environ.get("RUBRIC_JUDGE_RESP_CHARS", "13312"))
CONV_CHARS = int(os.environ.get("RUBRIC_JUDGE_CONV_CHARS", "8192"))
TIMEOUT = float(os.environ.get("RUBRIC_JUDGE_TIMEOUT", "180"))
RETRIES = int(os.environ.get("RUBRIC_JUDGE_RETRIES", "3"))
WORKERS = int(os.environ.get("RUBRIC_JUDGE_WORKERS", "128"))
SYSTEM_PROMPT = "You are a strict, careful medical response grader."

STATS = {"calls": 0, "retry": 0, "retry_ok": 0, "fail": 0}


def grade_one(conv_text, response, criterion, url):
    """Probability that the response satisfies one criterion; 0.5 if every attempt fails."""
    user = (
        f"Conversation:\n{conv_text[:CONV_CHARS]}\n\n"
        f"Response to evaluate:\n{response[:RESP_CHARS]}\n\n"
        f"Criterion: {criterion}\n\n"
        f"Does the response satisfy this criterion? Answer with ONLY YES or NO."
    )
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(RETRIES):
        try:
            r = requests.post(url, json=payload, timeout=TIMEOUT).json()
            top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            ly = max([e["logprob"] for e in top if e["token"].strip().upper().startswith("Y")], default=-20.0)
            ln = max([e["logprob"] for e in top if e["token"].strip().upper().startswith("N")], default=-20.0)
            if attempt:
                STATS["retry_ok"] += 1
            return float(1.0 / (1.0 + np.exp(-(ly - ln) / JT)))
        except Exception:
            STATS["retry"] += 1
            if attempt < RETRIES - 1:
                time.sleep(0.4 * (3**attempt) * (0.7 + 0.6 * random.random()))
    STATS["fail"] += 1
    return 0.5


def grade_batch(items):
    """items: [(conv_text, response, [criterion, ...]), ...] -> [np.array(M_i), ...]"""
    jobs = [(si, ri) for si, (_c, _r, crits) in enumerate(items) for ri in range(len(crits))]
    out = [np.zeros(len(c[2]), dtype=float) for c in items]
    if not jobs:
        return out

    def run(kv):
        k, (si, ri) = kv
        conv, resp, crits = items[si]
        return si, ri, grade_one(conv, resp, crits[ri], JUDGE_URLS[k % len(JUDGE_URLS)])

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as ex:
        for si, ri, v in ex.map(run, list(enumerate(jobs))):
            out[si][ri] = v
    STATS["calls"] += len(jobs)
    if STATS["fail"]:
        print(
            f"[rubric_judge] calls={STATS['calls']} failed={STATS['fail']} "
            f"({STATS['fail'] / STATS['calls'] * 100:.2f}% replaced by 0.5)",
            file=sys.stderr,
            flush=True,
        )
    return out


def util_from(points, met):
    """Utility of each rubric: for a negatively weighted rubric, not meeting it is good."""
    pts = np.asarray(points, dtype=float)
    return np.where(pts >= 0, met, 1.0 - met)


def rubric_score(points, met_binary):
    """HealthBench-style score: sum(c_l * met_l) / sum(max(c_l, 0))."""
    pts = np.asarray(points, dtype=float)
    denom = max(float(np.maximum(pts, 0).sum()), 1e-9)
    return float((pts * met_binary).sum() / denom)
