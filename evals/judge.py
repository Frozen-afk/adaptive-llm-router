"""Answer scoring for evals: LLM-as-judge with a deterministic offline proxy."""

from __future__ import annotations

import hashlib
import json
import os
import re

import httpx

from router.features import content_tokens, tokenize


def _key_point_coverage(answer_tokens: set[str], key_points: list[str]) -> float:
    if not key_points:
        return 0.0
    scores: list[float] = []
    for point in key_points:
        point_tokens = set(content_tokens(point))
        if not point_tokens:
            continue
        matched = sum(1 for token in point_tokens if token in answer_tokens)
        scores.append(matched / len(point_tokens))
    return sum(scores) / len(scores) if scores else 0.0


def score_offline(prompt: str, answer: str, reference: str = "", key_points: list[str] | None = None) -> float:
    """Deterministic 0-100 proxy score. It is NOT a correctness judge.

    It rewards overlap with reference key points and the prompt, answer
    structure and a reasonable length. An LLM judge should be used with a real
    provider; this proxy exists so the harness runs with zero API keys.
    """
    key_points = key_points or []
    if not answer or not answer.strip():
        return 0.0
    answer_tokens = set(tokenize(answer))
    prompt_terms = [token for token in tokenize(prompt) if len(token) > 1 and token not in {"the", "and", "for", "with", "that", "this", "what", "how", "why", "when", "which", "who", "does", "are", "you", "from"}]
    prompt_terms_set = set(prompt_terms)
    overlap = len(prompt_terms_set & answer_tokens)
    relevance = min(1.0, overlap / max(1, min(6, len(prompt_terms_set))))
    coverage = _key_point_coverage(answer_tokens, key_points)

    lowered = answer.lower()
    words = answer.split()
    sentence_like = 0.35 if len(words) >= 3 and (answer.rstrip()[-1] in ".!?`" or "\n" in answer) else 0.0
    organized = 0.35 if ("\n" in answer or "```" in answer or "- " in answer or re.search(r"(?m)^\s*\d+\.", answer)) else 0.0
    developed = 0.30 if len(answer) >= 120 and len(words) >= 15 else 0.0
    structure = sentence_like + organized + developed

    length = len(answer)
    if length < 20:
        length_score = 0.2
    elif length < 60:
        length_score = 0.6
    elif length <= 1500:
        length_score = 1.0
    elif length <= 3000:
        length_score = 0.7
    else:
        length_score = 0.3

    score = 50.0 * coverage + 20.0 * relevance + 20.0 * structure + 10.0 * length_score
    # A tiny deterministic tie-breaker for reference overlap, capped at 100.
    reference_tokens = set(content_tokens(reference)) if reference else set()
    if reference_tokens:
        score += 2.0 * len(reference_tokens & answer_tokens) / len(reference_tokens)
    return round(max(0.0, min(100.0, score)), 2)


_JUDGE_SYSTEM = (
    "You are a strict evaluator of assistant answers. Score the answer from 0 to 100 "
    "for correctness, completeness and clarity compared with the reference. "
    "Return only a JSON object with keys 'score' (number 0-100) and 'reason' (short string)."
)


class JudgeError(RuntimeError):
    pass


def parse_judge_json(content: str) -> dict:
    """Extract the first valid JSON object with balanced braces.

    A non-greedy ``\\{.*?\\}`` regex stops at a closing brace inside the
    ``reason`` string and breaks valid judge output. This scanner respects
    JSON strings and escapes, and tries later opening braces if the first
    candidate is not valid JSON.
    """
    starts = [index for index, character in enumerate(content) if character == "{"]
    for start in starts:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(content)):
            character = content[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    candidate = content[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
    raise ValueError("judge response did not contain a valid JSON object")


class Judge:
    def __init__(
        self,
        mode: str = "offline",
        model: str = "",
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout: float = 90.0,
    ) -> None:
        if mode not in {"offline", "llm"}:
            raise ValueError("judge mode must be 'offline' or 'llm'")
        self.mode = mode
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = httpx.Client(timeout=timeout)
        self.calls = 0
        self.failures = 0
        self.cache_hits = 0
        self._cache: dict[str, float] = {}

    @classmethod
    def from_env(cls, mode: str = "auto", env: dict[str, str] | None = None) -> "Judge":
        env = dict(os.environ if env is None else env)
        if mode == "offline":
            return cls(mode="offline")
        model = env.get("JUDGE_MODEL", "").strip()
        base_url = (env.get("JUDGE_BASE_URL") or env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
        api_key = env.get("JUDGE_API_KEY") or env.get("OPENAI_API_KEY") or ""
        remote_ready = bool(model) and (bool(api_key) or "api.openai.com" not in base_url)
        if mode == "auto":
            return cls(mode="llm", model=model, base_url=base_url, api_key=api_key) if remote_ready else cls(mode="offline")
        if mode == "llm":
            if not model:
                raise ValueError("LLM judge mode needs JUDGE_MODEL (or --judge-mode offline)")
            return cls(mode="llm", model=model, base_url=base_url, api_key=api_key)
        raise ValueError("judge mode must be auto, offline or llm")

    def describe(self) -> dict:
        if self.mode == "offline":
            return {
                "mode": "offline",
                "scorer": "offline_proxy_v1",
                "note": "Deterministic structural + keyword-overlap proxy. Not a correctness score.",
            }
        return {
            "mode": "llm",
            "model": self.model,
            "base_url": self.base_url,
            "calls": self.calls,
            "fallback_to_offline": self.failures,
            "cache_hits": self.cache_hits,
            "cache_entries": len(self._cache),
        }

    def _score_llm(self, prompt: str, answer: str, reference: str, key_points: list[str]) -> float:
        cache_key = hashlib.sha256(f"{prompt}\n{answer}\n{reference}".encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            self.cache_hits += 1
            return self._cache[cache_key]
        user = (
            f"Prompt:\n{prompt}\n\nReference answer:\n{reference or '(none)'}\n\n"
            f"Key points: {', '.join(key_points) if key_points else '(none)'}\n\n"
            f"Assistant answer:\n{answer}\n\nReturn the JSON score now."
        )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 200,
        }
        self.calls += 1
        try:
            response = self._client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"] or ""
            parsed = parse_judge_json(content)
            score = float(parsed["score"])
            if score < 0 or score > 100:
                raise ValueError("judge score out of range")
        except Exception as exc:
            self.failures += 1
            raise JudgeError(f"LLM judge failed: {type(exc).__name__}: {exc}") from exc
        self._cache[cache_key] = score
        return score

    def score(self, prompt: str, answer: str, reference: str = "", key_points: list[str] | None = None) -> float:
        if self.mode == "llm":
            try:
                return self._score_llm(prompt, answer, reference, key_points or [])
            except JudgeError:
                # Keep the run alive, but expose the fallback count in the report.
                return score_offline(prompt, answer, reference, key_points)
        return score_offline(prompt, answer, reference, key_points)

    def close(self) -> None:
        self._client.close()
