"""Локальная замена модели выбора CLM (только для разработки, это не банковский CLM).

POST /v1/systemone  {model, state, questions}  ->  {answers: {name: {choice, probabilities}}}
Вероятности берутся из top logprobs токена-метки в ответе Ollama chat.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import string
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("clm-emulator")

LABELS = string.ascii_uppercase + string.ascii_lowercase  # 52 однобуквенные метки

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://host.docker.internal:11434").rstrip("/")
MODEL = os.environ.get("CLM_EMULATOR_MODEL", "gpt-oss:20b")
NUM_PREDICT = int(os.environ.get("CLM_EMULATOR_NUM_PREDICT", "512"))
CONCURRENCY = int(os.environ.get("CLM_EMULATOR_CONCURRENCY", "2"))
TIMEOUT = float(os.environ.get("CLM_EMULATOR_TIMEOUT_SEC", "300"))


def _parse_think(raw: str) -> bool | str:
    value = raw.strip().lower()
    if value in ("false", "0", "off", "no"):
        return False
    if value in ("true", "1", "on", "yes"):
        return True
    if value in ("low", "medium", "high"):
        return value
    raise ValueError(f"CLM_EMULATOR_THINK must be false/true/low/medium/high, got {raw!r}")


THINK = _parse_think(os.environ.get("CLM_EMULATOR_THINK", "low"))

SYSTEM = (
    "You are a classifier. You are given a dialog state, a question and a list of options, "
    "each marked with a single-character label. Choose the one option that fits best. "
    "Answer with exactly one label character and nothing else."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT))
    app.state.sem = asyncio.Semaphore(max(1, CONCURRENCY))
    yield
    await app.state.http.aclose()


app = FastAPI(title="clm-emulator", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


def build_prompt(state: str, instructions: str, labeled: list[tuple[str, str, str]]) -> str:
    options = "\n".join(f"{label}: {desc}" for label, _key, desc in labeled)
    return (
        f"State:\n{state}\n\nQuestion:\n{instructions}\n\n"
        f"Options:\n{options}\n\nAnswer with one label."
    )


def distribution(entry: dict[str, Any], labels: set[str]) -> dict[str, float]:
    """Softmax по меткам, присутствующим среди top_logprobs; у отсутствующих меток 0."""
    found: dict[str, float] = {}
    for item in entry.get("top_logprobs") or []:
        token = str(item.get("token", "")).strip()
        logprob = item.get("logprob")
        if token in labels and isinstance(logprob, (int, float)) and token not in found:
            found[token] = float(logprob)
    if not found:
        return {}
    top = max(found.values())
    weights = {label: math.exp(lp - top) for label, lp in found.items()}
    total = sum(weights.values())
    return {label: weights.get(label, 0.0) / total for label in labels}


async def ask_once(
    http: httpx.AsyncClient, user: str, labels: set[str]
) -> tuple[str, dict[str, float]] | None:
    body = {
        "model": MODEL,
        "stream": False,
        "think": THINK,
        "logprobs": True,
        "top_logprobs": 20,
        "options": {"temperature": 0, "num_predict": NUM_PREDICT},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
    }
    try:
        response = await http.post(f"{OLLAMA_BASE_URL}/api/chat", json=body)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"ollama unreachable: {exc!r}") from exc
    if response.status_code >= 400:
        raise HTTPException(502, f"ollama {response.status_code}: {response.text[:300]}")
    data = response.json()
    answer = str((data.get("message") or {}).get("content") or "").strip()
    if answer not in labels:
        return None
    for entry in reversed(data.get("logprobs") or []):
        if str(entry.get("token", "")).strip() == answer:
            probs = distribution(entry, labels)
            if probs:
                return answer, probs
            break
    return None


async def answer_question(
    app: FastAPI, name: str, question: dict[str, Any], state: str
) -> dict[str, Any]:
    started = time.perf_counter()
    criteria = {str(k): str(v) for k, v in (question.get("criteria") or {}).items()}
    if not criteria:
        raise HTTPException(422, f"question {name!r} has no criteria")
    if len(criteria) > len(LABELS):
        logger.warning(
            "question %s has %d criteria, keeping first %d", name, len(criteria), len(LABELS)
        )
    labeled = [
        (LABELS[i], key, desc)
        for i, (key, desc) in enumerate(criteria.items())
        if i < len(LABELS)
    ]
    by_label = {label: key for label, key, _ in labeled}
    prompt = build_prompt(state, str(question.get("instructions") or ""), labeled)
    result = None
    async with app.state.sem:
        for _ in range(2):
            result = await ask_once(app.state.http, prompt, set(by_label))
            if result:
                break
    if result:
        label, probs = result
        choice = by_label[label]
        probabilities = {key: 0.0 for key in criteria}
        for lab, p in probs.items():
            probabilities[by_label[lab]] = p
    else:
        choice = labeled[0][1]
        logger.warning("question %s: no valid label after retry, uniform fallback", name)
        share = 1.0 / len(labeled)
        probabilities = {key: (share if key in by_label.values() else 0.0) for key in criteria}
    elapsed = (time.perf_counter() - started) * 1000
    logger.info(
        "question=%s choice=%s top=%.3f elapsed_ms=%.0f",
        name,
        choice,
        max(probabilities.values()),
        elapsed,
    )
    return {"choice": choice, "probabilities": probabilities}


@app.post("/v1/systemone")
async def systemone(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "invalid JSON") from exc
    questions = body.get("questions") if isinstance(body, dict) else None
    if not isinstance(questions, dict) or not questions:
        raise HTTPException(422, "questions must be a non-empty object")
    state = str(body.get("state") or "")
    names = list(questions)
    results = await asyncio.gather(
        *(answer_question(request.app, n, questions[n], state) for n in names)
    )
    return {"answers": dict(zip(names, results, strict=True))}
