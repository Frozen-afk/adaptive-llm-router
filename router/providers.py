"""Model providers: a deterministic offline mock and an OpenAI-compatible client."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from .config import Settings
from .domains import classify_domain
from .features import content_tokens, estimate_tokens, tokenize


@dataclass
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


@dataclass
class StreamChunk:
    """One piece of a streamed completion, or final finish/usage metadata."""

    content: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


_RETRYABLE_UPSTREAM_STATUS = {429}


def _is_retryable_status(status_code: int) -> bool:
    return status_code in _RETRYABLE_UPSTREAM_STATUS or 500 <= status_code <= 599


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int = 502,
        *,
        upstream_status: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.upstream_status = upstream_status
        if retryable is None:
            retryable = status_code == 429 or status_code >= 500
        self.retryable = bool(retryable)


# A tiny deterministic answer bank for the preloaded demo prompts. It is not a
# language model; it exists so the offline demo shows realistic structured text.
_KNOWLEDGE: list[dict] = [
    {
        "triggers": ("capital of france", "france's capital", "capital city of france", "france capital"),
        "small": "Paris is the capital of France.",
        "strong": (
            "Paris is the capital of France.\n\n"
            "Key points:\n"
            "- Paris is in north-central France, on the Seine river.\n"
            "- It is the country's political, cultural and economic centre.\n"
            "- The wider Paris region is the most populous in France.\n\n"
            "In short: France -> Paris."
        ),
    },
    {
        "triggers": ("capital of germany", "germany's capital", "capital city of germany", "germany capital"),
        "small": "Berlin is the capital of Germany.",
        "strong": (
            "Berlin is the capital of Germany.\n\n"
            "Key points:\n"
            "- Berlin is a city-state and one of Germany's 16 federal states.\n"
            "- It became the capital of a reunified Germany in 1990.\n"
            "- It is the largest city in Germany by population."
        ),
    },
    {
        "triggers": ("largest planet",),
        "small": "Jupiter is the largest planet in the Solar System.",
        "strong": (
            "Jupiter is the largest planet in the Solar System.\n\n"
            "Key points:\n"
            "- It has more mass than all the other planets combined.\n"
            "- It is a gas giant, mainly made of hydrogen and helium.\n"
            "- Its Great Red Spot is a storm larger than Earth."
        ),
    },
    {
        "triggers": ("speed of light",),
        "small": "The speed of light in vacuum is about 299,792 kilometres per second.",
        "strong": (
            "The speed of light in a vacuum is exactly 299,792,458 metres per second "
            "(about 300,000 km/s).\n\n"
            "Key points:\n"
            "- It is a fixed constant, c, in physics.\n"
            "- Light moves slower in materials such as glass or water.\n"
            "- The value is exact because the metre is defined from it."
        ),
    },
    {
        "triggers": ("list comprehension",),
        "small": (
            "A list comprehension builds a list in one line, for example:\n"
            "`squares = [x * x for x in range(5)]`."
        ),
        "strong": (
            "A list comprehension is a compact way to build a list from an iterable.\n\n"
            "Example:\n"
            "```python\n"
            "squares = [x * x for x in range(5)]          # [0, 1, 4, 9, 16]\n"
            "evens = [x for x in range(10) if x % 2 == 0]  # [0, 2, 4, 6, 8]\n"
            "```\n\n"
            "Key points:\n"
            "1. The form is `[expression for item in iterable if condition]`.\n"
            "2. It is faster and shorter than an equivalent `for` loop with `append`.\n"
            "3. Keep it simple: deeply nested comprehensions are harder to read.\n\n"
            "Complexity: O(n) time and O(k) extra space for k results."
        ),
    },
    {
        "triggers": ("two indices", "add up to a target", "two sum", "two-sum"),
        "small": (
            "Loop over each pair of indices (i, j) and return the first pair whose "
            "values add up to the target."
        ),
        "strong": (
            "Use a hash map from value to index. For each number, check whether "
            "`target - number` was seen earlier.\n\n"
            "```python\n"
            "def two_sum(nums, target):\n"
            "    seen = {}\n"
            "    for i, value in enumerate(nums):\n"
            "        need = target - value\n"
            "        if need in seen:\n"
            "            return [seen[need], i]\n"
            "        seen[value] = i\n"
            "    return []\n"
            "```\n\n"
            "Key points:\n"
            "- Time complexity: O(n) average, because each lookup is O(1).\n"
            "- Space complexity: O(n) for the hash map.\n"
            "- The brute-force nested loop is O(n^2) time and O(1) space.\n\n"
            "Caveat: the input is assumed to have exactly one valid answer."
        ),
    },
    {
        "triggers": ("train travels 240", "speeds up by 20"),
        "small": "The train travels 240 km first, then 0.20 more per hour, so add the two distances.",
        "strong": (
            "The train travels 585.6 km in total.\n\n"
            "Steps:\n"
            "1. First leg: 240 km in 2.5 hours, so speed = 240 / 2.5 = 96 km/h.\n"
            "2. New speed: 96 x 1.20 = 115.2 km/h.\n"
            "3. Second leg: 115.2 x 3 = 345.6 km.\n"
            "4. Total: 240 + 345.6 = 585.6 km.\n\n"
            "Answer: 585.6 km. Check: the second leg is longer because both the "
            "speed and the time increase."
        ),
    },
    {
        "triggers": ("rate limiter", "requests per minute per user"),
        "small": "Use a counter per user with a one-minute expiry, and reject requests above 100.",
        "strong": (
            "Use a Redis-backed token bucket per user when bursts are acceptable; "
            "use a sliding-window counter when the limit must be exact.\n\n"
            "Design:\n"
            "1. Key each bucket by `user_id` and store it in Redis so all three "
            "servers see the same state.\n"
            "2. Token bucket: capacity 100, refill 100/60 tokens per second. Each "
            "request takes one token. Atomic Lua script avoids races.\n"
            "3. Sliding window: count requests in the last 60 seconds with a sorted "
            "set or a two-bucket counter. Reject when the count reaches 100.\n"
            "4. Return HTTP 429 with a `Retry-After` header. Fail open or closed "
            "based on the risk of over-limiting.\n\n"
            "Trade-offs:\n"
            "- Token bucket allows short bursts and uses O(1) memory per user.\n"
            "- Sliding window is stricter but needs more memory and bookkeeping.\n"
            "- Redis adds a network hop and a single point of failure; use a "
            "replica or local fallback."
        ),
    },
    {
        "triggers": ("review a pull request", "pull request review"),
        "small": "Hi, could you please review my pull request when you have a few minutes? Thanks!",
        "strong": (
            "Subject: Quick review request for the pull request\n\n"
            "Hi [Name],\n\n"
            "Could you review my pull request when you have a few minutes? It "
            "changes [area] and the tests pass locally. I would value your "
            "feedback on [specific point] before I merge.\n\n"
            "Thanks,\n"
            "[Your name]"
        ),
    },
]


def _matched_knowledge(prompt: str) -> dict | None:
    lowered = prompt.lower()
    for item in _KNOWLEDGE:
        if any(trigger in lowered for trigger in item["triggers"]):
            return item
    return None


def _top_keywords(prompt: str, limit: int = 6) -> list[str]:
    tokens = [token for token in content_tokens(prompt) if len(token) > 2 and not token.isdigit()]
    counts = Counter(tokens)
    seen: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.append(token)
    ranked = sorted(seen, key=lambda token: (-counts[token], seen.index(token)))
    return ranked[:limit]


def mock_answer(prompt: str, tier: str, domain: str) -> str:
    """Build a deterministic, template-based answer. No model is called."""
    knowledge = _matched_knowledge(prompt)
    if knowledge is not None:
        return knowledge["strong"] if tier == "strong" else knowledge["small"]

    keywords = _top_keywords(prompt)
    topic = ", ".join(keywords[:4]) if keywords else "the request"
    if tier == "small":
        if domain == "coding":
            return f"Short answer: loop over the input and apply the main rule for {topic}. Check edge cases."
        if domain == "math":
            return f"Short answer: set up the standard formula for {topic}, then compute each term."
        if domain == "writing":
            return f"Short draft: focus on {topic} in two or three clear sentences."
        return f"Short answer: {topic}. Use the simplest standard approach and verify the result."

    lines = [f"Answer: {topic}."]
    if domain == "coding":
        lines += [
            "",
            "Approach:",
            "1. State the input, output and edge cases for the function.",
            "2. Pick the simplest data structure that fits the constraints.",
            "3. Write the implementation, then test small and empty inputs.",
            "",
            "Complexity: discuss time and space cost in terms of the input size.",
        ]
    elif domain == "math":
        lines += [
            "",
            "Steps:",
            "1. Write down the given quantities and the unit of the answer.",
            "2. Choose the formula that connects them.",
            "3. Substitute, compute and check the result with an estimate.",
        ]
    elif domain == "writing":
        lines += [
            "",
            "Draft plan:",
            "1. Open with the purpose and the audience.",
            "2. Cover the main point in a short paragraph.",
            "3. Close with one clear action or takeaway.",
        ]
    else:
        lines += [
            "",
            "Key points:",
            "1. State the main claim about the topic.",
            "2. Give the reason and one concrete example.",
            "3. Name the cost, risk or exception.",
            "",
            "Caveat: assumptions should be checked before acting on this answer.",
        ]
    return "\n".join(lines)


class MockProvider:
    """Deterministic fake provider with optional simulated latency."""

    name = "mock"
    is_mock = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.calls = 0

    def tier_for(self, model: str) -> str:
        lowered = model.lower()
        if lowered == self.settings.strong_model.lower():
            return "strong"
        if lowered == self.settings.small_model.lower():
            return "small"
        if any(marker in lowered for marker in ("mini", "small", "haiku", "flash", "local")):
            return "small"
        return "strong"

    async def complete(
        self, model: str, messages: list[dict], params: dict | None = None, tier: str | None = None
    ) -> Completion:
        self.calls += 1
        tier = self.tier_for(model)
        delay_ms = self.settings.mock_strong_latency_ms if tier == "strong" else self.settings.mock_small_latency_ms
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user_text = message.get("content", "")
                break
        if not user_text:
            user_text = messages[-1].get("content", "") if messages else ""
        domain, _confidence, _scores = classify_domain(user_text)
        content = mock_answer(user_text, tier, domain)
        prompt_text = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
        return Completion(
            content=content,
            prompt_tokens=estimate_tokens(prompt_text) + 4,
            completion_tokens=estimate_tokens(content),
            finish_reason="stop",
        )

    async def stream(
        self, model: str, messages: list[dict], params: dict | None = None, tier: str | None = None
    ) -> AsyncIterator[StreamChunk]:
        completion = await self.complete(model, messages, params, tier)
        pieces = re.findall(r"\S+\s*", completion.content)
        if not pieces and completion.content:
            pieces = [completion.content]
        for index in range(0, len(pieces), 3):
            yield StreamChunk(content="".join(pieces[index:index + 3]))
        yield StreamChunk(
            finish_reason=completion.finish_reason,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
        )

    async def aclose(self) -> None:
        return None


_PASSTHROUGH_FIELDS = (
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "stop",
    "presence_penalty", "frequency_penalty", "seed", "response_format",
)


class OpenAICompatibleProvider:
    """One or two OpenAI-compatible endpoints, selected by tier."""

    name = "openai"
    is_mock = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
        self._small_base = (settings.small_base_url or settings.openai_base_url).rstrip("/")
        self._small_key = settings.small_api_key or settings.openai_api_key
        self._strong_base = (settings.strong_base_url or settings.openai_base_url).rstrip("/")
        self._strong_key = settings.strong_api_key or settings.openai_api_key

    def _endpoint(self, tier: str) -> tuple[str, str]:
        if tier == "strong":
            return self._strong_base, self._strong_key
        return self._small_base, self._small_key

    @property
    def _attempts(self) -> int:
        return max(0, int(self.settings.upstream_max_retries)) + 1

    def _retry_delay(self, attempt: int) -> float:
        base = max(0.0, float(self.settings.upstream_retry_base_delay))
        cap = max(0.0, float(self.settings.upstream_retry_max_delay))
        delay = min(cap, base * (2 ** attempt))
        # Full jitter with a lower bound of half the exponential delay.
        return delay * random.uniform(0.5, 1.0)

    @staticmethod
    def _upstream_error(status_code: int, detail: str) -> ProviderError:
        return ProviderError(
            f"Upstream returned HTTP {status_code}: {detail[:500]}",
            502,
            upstream_status=status_code,
            retryable=_is_retryable_status(status_code),
        )

    async def _post_with_retries(self, url: str, payload: dict, headers: dict) -> httpx.Response:
        attempts = self._attempts
        last_error: ProviderError | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_error = ProviderError(f"Upstream request failed: {exc}", 502, retryable=True)
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._retry_delay(attempt))
                    continue
                raise last_error from exc
            if _is_retryable_status(response.status_code):
                last_error = self._upstream_error(response.status_code, response.text)
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._retry_delay(attempt))
                    continue
                raise last_error
            if response.status_code >= 400:
                raise self._upstream_error(response.status_code, response.text)
            return response
        if last_error is not None:
            raise last_error
        raise ProviderError("Upstream request failed", 502, retryable=True)

    async def _open_stream(self, url: str, payload: dict, headers: dict) -> httpx.Response:
        attempts = self._attempts
        last_error: ProviderError | None = None
        for attempt in range(attempts):
            request = self._client.build_request("POST", url, json=payload, headers=headers)
            try:
                response = await self._client.send(request, stream=True)
            except httpx.HTTPError as exc:
                last_error = ProviderError(f"Upstream request failed: {exc}", 502, retryable=True)
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._retry_delay(attempt))
                    continue
                raise last_error from exc
            if _is_retryable_status(response.status_code):
                detail = (await response.aread()).decode("utf-8", "replace")
                await response.aclose()
                last_error = self._upstream_error(response.status_code, detail)
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._retry_delay(attempt))
                    continue
                raise last_error
            if response.status_code >= 400:
                detail = (await response.aread()).decode("utf-8", "replace")
                await response.aclose()
                raise self._upstream_error(response.status_code, detail)
            return response
        if last_error is not None:
            raise last_error
        raise ProviderError("Upstream request failed", 502, retryable=True)

    @staticmethod
    def _parse_stream_event(event: str) -> tuple[bool, StreamChunk | None]:
        if not event or event == "[DONE]":
            return event == "[DONE]", None
        try:
            data = json.loads(event)
        except ValueError as exc:
            raise ProviderError("Upstream returned an invalid streaming event", 502) from exc
        if not isinstance(data, dict):
            return False, None
        if data.get("error"):
            error = data["error"]
            detail = error.get("message") if isinstance(error, dict) else str(error)
            raise ProviderError(f"Upstream stream error: {detail}", 502, retryable=False)
        choices = data.get("choices") or []
        usage = data.get("usage") or {}
        content = ""
        finish_reason = None
        if choices and isinstance(choices[0], dict):
            choice = choices[0]
            delta = choice.get("delta") or {}
            raw_content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(raw_content, list):
                content = "".join(
                    str(part.get("text") or "") for part in raw_content if isinstance(part, dict)
                )
            elif raw_content is not None:
                content = str(raw_content)
            finish_reason = choice.get("finish_reason")
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if not content and not finish_reason and prompt_tokens is None and completion_tokens is None:
            return False, None
        return False, StreamChunk(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            completion_tokens=int(completion_tokens) if completion_tokens is not None else None,
        )

    def _endpoint_for(self, model: str, tier: str | None = None) -> tuple[str, str]:
        if tier in {"small", "strong"}:
            return self._endpoint(tier)
        # Explicit passthrough requests use the default OpenAI-compatible
        # endpoint unless the caller asked for the configured small model (which
        # may live on its own local endpoint). This keeps cloud models such as
        # gpt-4.1-mini off a local Ollama server when only SMALL_BASE_URL is set.
        if model == self.settings.small_model:
            return self._small_base, self._small_key
        if model == self.settings.strong_model:
            return self._strong_base, self._strong_key
        return self.settings.openai_base_url.rstrip("/"), self.settings.openai_api_key

    async def complete(
        self, model: str, messages: list[dict], params: dict | None = None, tier: str | None = None
    ) -> Completion:
        params = params or {}
        base_url, api_key = self._endpoint_for(model, tier)
        if not base_url:
            raise ProviderError("No upstream base URL is configured", 500)
        payload: dict = {"model": model, "messages": messages, "stream": False}
        for field in _PASSTHROUGH_FIELDS:
            if params.get(field) is not None:
                payload[field] = params[field]
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        response = await self._post_with_retries(f"{base_url}/chat/completions", payload, headers)
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Upstream returned an invalid chat completion response", 502) from exc
        if not isinstance(content, str):
            content = str(content)
        prompt_text = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
        raw_prompt_tokens = usage.get("prompt_tokens")
        raw_completion_tokens = usage.get("completion_tokens")
        return Completion(
            content=content,
            prompt_tokens=(
                int(raw_prompt_tokens)
                if raw_prompt_tokens is not None
                else estimate_tokens(prompt_text) + 4
            ),
            completion_tokens=(
                int(raw_completion_tokens)
                if raw_completion_tokens is not None
                else estimate_tokens(content)
            ),
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def stream(
        self, model: str, messages: list[dict], params: dict | None = None, tier: str | None = None
    ) -> AsyncIterator[StreamChunk]:
        params = params or {}
        base_url, api_key = self._endpoint_for(model, tier)
        if not base_url:
            raise ProviderError("No upstream base URL is configured", 500)
        payload: dict = {"model": model, "messages": messages, "stream": True}
        if self.settings.stream_include_usage:
            payload["stream_options"] = {"include_usage": True}
        for field in _PASSTHROUGH_FIELDS:
            if params.get(field) is not None:
                payload[field] = params[field]
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        response = await self._open_stream(f"{base_url}/chat/completions", payload, headers)
        buffer: list[str] = []
        try:
            try:
                async for line in response.aiter_lines():
                    if line == "":
                        if not buffer:
                            continue
                        event = "\n".join(buffer)
                        buffer = []
                    elif line.startswith("data:"):
                        buffer.append(line[5:].lstrip())
                        continue
                    else:
                        # Comments, event names and ids are not content.
                        continue
                    done, chunk = self._parse_stream_event(event)
                    if chunk is not None:
                        yield chunk
                    if done:
                        return
            except httpx.HTTPError as exc:
                raise ProviderError(f"Upstream stream failed: {exc}", 502, retryable=True) from exc
            if buffer:
                _done, chunk = self._parse_stream_event("\n".join(buffer))
                if chunk is not None:
                    yield chunk
        finally:
            await response.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()


def make_provider(settings: Settings):
    if settings.provider == "mock":
        return MockProvider(settings)
    if settings.provider in {"openai", "openai_compatible"}:
        return OpenAICompatibleProvider(settings)
    raise ValueError(f"Unknown PROVIDER={settings.provider!r}; use 'mock' or 'openai'")


def request_fingerprint(prompt: str, tier: str) -> str:
    """Small deterministic id helper used by tests and mock responses."""
    return hashlib.sha256(f"{tier}:{prompt}".encode("utf-8")).hexdigest()[:12]


def tokenize_preview(text: str, limit: int = 8) -> list[str]:
    return tokenize(text)[:limit]
