"""Tests for Phase 3: streaming, retries/fallback, Redis cache, auth and limits."""

from __future__ import annotations

import asyncio
import fnmatch
import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from router.app import create_app
from router.cache import SemanticCache
from router.config import Settings
from router.embeddings import HashEmbedder
from router.features import cache_guard, hash_embed
from router.providers import (
    Completion,
    OpenAICompatibleProvider,
    ProviderError,
    StreamChunk,
)
from router.redis_cache import RedisCacheBackend, make_cache_backend
from router.service import RouterService
from tests.conftest import make_client

SIMPLE = "What is the capital of France?"
HARD = (
    "Design a rate limiter for a public API that allows 100 requests per minute per user "
    "across three servers. Compare token bucket and sliding window, and explain the trade-offs."
)


def _read_sse(response) -> tuple[list[dict], bool]:
    events: list[dict] = []
    done = False
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        events.append(json.loads(data))
    return events, done


def _assembled(events: list[dict]) -> str:
    return "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )


def _stream_post(client: TestClient, body: dict, headers: dict | None = None):
    return client.stream("POST", "/v1/chat/completions", json=body, headers=headers or {})


# ---- streaming ---------------------------------------------------------

def test_streaming_auto_miss_streams_chunks_caches_and_logs_at_end(client: TestClient, app) -> None:
    body = {"model": "auto", "messages": [{"role": "user", "content": SIMPLE}], "stream": True}
    with _stream_post(client, body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-router-cache"] == "MISS"
        assert response.headers["x-router-route"] == "small"
        assert response.headers["x-router-model"] == "mock-small"
        events, done = _read_sse(response)
    assert done is True
    assert len(events) >= 3
    assert events[0]["object"] == "chat.completion.chunk"
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert _assembled(events) == "Paris is the capital of France."
    final = events[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"]["total_tokens"] > 0
    assert final["router"]["cache_hit"] is False
    assert final["router"]["route"] == "small"
    assert final["router"]["estimated_cost_usd"] > 0
    assert len({event["id"] for event in events}) == 1
    calls_after_first = app.state.service.provider.calls
    assert calls_after_first == 1

    stats = client.get("/stats").json()
    assert stats["total_requests"] == 1
    assert stats["cache"]["entries"] == 1

    with _stream_post(client, body) as second:
        assert second.status_code == 200
        assert second.headers["x-router-cache"] == "HIT"
        assert second.headers["x-router-route"] == "cache"
        assert second.headers["x-router-model"] == "mock-small"
        hit_events, hit_done = _read_sse(second)
    assert hit_done is True
    assert _assembled(hit_events) == "Paris is the capital of France."
    assert hit_events[-1]["router"]["cache_hit"] is True
    assert hit_events[-1]["router"]["route"] == "cache"
    assert app.state.service.provider.calls == calls_after_first
    stats = client.get("/stats").json()
    assert stats["total_requests"] == 2
    assert stats["cache_hits"] == 1


def test_streaming_passthrough_and_cache_bypass(client: TestClient, app) -> None:
    body = {"model": "mock-strong", "messages": [{"role": "user", "content": SIMPLE}], "stream": True}
    with _stream_post(client, body) as response:
        assert response.status_code == 200
        assert response.headers["x-router-cache"] == "BYPASS"
        assert response.headers["x-router-route"] == "passthrough"
        events, done = _read_sse(response)
    assert done is True
    assert _assembled(events) == (
        "Paris is the capital of France.\n\nKey points:\n"
        "- Paris is in north-central France, on the Seine river.\n"
        "- It is the country's political, cultural and economic centre.\n"
        "- The wider Paris region is the most populous in France.\n\n"
        "In short: France -> Paris."
    )
    assert events[-1]["router"]["route"] == "passthrough"
    assert events[-1]["router"]["cache_hit"] is False
    assert client.get("/stats").json()["cache"]["entries"] == 0

    bypass = {"model": "auto", "messages": [{"role": "user", "content": SIMPLE}], "stream": True}
    with _stream_post(client, bypass, {"x-router-cache": "off"}) as response:
        assert response.headers["x-router-cache"] == "BYPASS"
        events, done = _read_sse(response)
    assert done and _assembled(events) == "Paris is the capital of France."
    assert client.get("/stats").json()["cache"]["entries"] == 0


def test_streaming_validation_errors_are_json(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "stream": True, "messages": []},
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_openai_sdk_can_stream(client: TestClient) -> None:
    async def run() -> None:
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver/v1") as http_client:
            sdk = AsyncOpenAI(api_key="test-key", base_url="http://testserver/v1", http_client=http_client)
            stream = await sdk.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": SIMPLE}],
                stream=True,
            )
            content = ""
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
                if chunk.choices and chunk.choices[0].delta.content:
                    content += chunk.choices[0].delta.content
            assert content == "Paris is the capital of France."
            last = chunks[-1]
            router = getattr(last, "router", None) or (last.model_extra or {}).get("router")
            assert router is not None and router["route"] == "small"
            assert last.usage is not None and last.usage.total_tokens > 0
            assert last.choices[0].finish_reason == "stop"

    asyncio.run(run())


# ---- provider retries and upstream streaming ---------------------------

def _openai_settings(**overrides) -> Settings:
    values = dict(
        provider="openai",
        openai_base_url="https://upstream.test/v1",
        openai_api_key="test-key",
        small_model="small-model",
        strong_model="strong-model",
        auto_model="auto",
        upstream_max_retries=2,
        upstream_retry_base_delay=0.01,
        upstream_retry_max_delay=0.04,
    )
    values.update(overrides)
    return Settings(**values)


def test_openai_provider_retries_429_and_5xx_with_jittered_backoff(monkeypatch) -> None:
    from router import providers

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(providers.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(providers.random, "uniform", lambda low, high: 1.0)
    calls = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, json={"error": "slow down"})
        if calls["count"] == 2:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    async def run() -> None:
        provider = OpenAICompatibleProvider(_openai_settings())
        old_client = provider._client
        await old_client.aclose()
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            completion = await provider.complete("strong-model", [{"role": "user", "content": "hi"}], tier="strong")
            assert completion.content == "ok"
            assert completion.prompt_tokens == 3 and completion.completion_tokens == 2
        finally:
            await provider.aclose()

    asyncio.run(run())
    assert calls["count"] == 3
    assert sleeps == pytest.approx([0.01, 0.02])


def test_openai_provider_does_not_retry_400_and_reports_exhausted_retries(monkeypatch) -> None:
    from router import providers

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(providers.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(providers.random, "uniform", lambda low, high: 0.5)

    async def run() -> None:
        bad_calls = {"count": 0}

        async def bad_handler(request: httpx.Request) -> httpx.Response:
            bad_calls["count"] += 1
            return httpx.Response(400, json={"error": "bad request"})

        provider = OpenAICompatibleProvider(_openai_settings())
        old_client = provider._client
        await old_client.aclose()
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(bad_handler))
        try:
            with pytest.raises(ProviderError) as info:
                await provider.complete("strong-model", [{"role": "user", "content": "hi"}], tier="strong")
            assert info.value.retryable is False
            assert info.value.upstream_status == 400
        finally:
            await provider.aclose()
        assert bad_calls["count"] == 1
        assert sleeps == []

        busy_calls = {"count": 0}

        async def busy_handler(request: httpx.Request) -> httpx.Response:
            busy_calls["count"] += 1
            return httpx.Response(503, json={"error": "busy"})

        provider = OpenAICompatibleProvider(_openai_settings())
        old_client = provider._client
        await old_client.aclose()
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(busy_handler))
        try:
            with pytest.raises(ProviderError) as info:
                await provider.complete("strong-model", [{"role": "user", "content": "hi"}], tier="strong")
            assert info.value.retryable is True
            assert info.value.upstream_status == 503
            assert info.value.status_code == 502
        finally:
            await provider.aclose()
        assert busy_calls["count"] == 3

    asyncio.run(run())
    assert sleeps == pytest.approx([0.005, 0.01])


def test_retry_delay_is_bounded_and_jittered() -> None:
    provider = OpenAICompatibleProvider(_openai_settings(upstream_retry_base_delay=0.25, upstream_retry_max_delay=2.0))
    delays = [provider._retry_delay(4) for _ in range(40)]
    # base * 2^4 = 4s, capped at 2s, then full jitter in [1s, 2s].
    assert all(1.0 <= delay <= 2.0 for delay in delays)
    assert len(set(delays)) > 1
    # Clean up the unused AsyncClient.
    asyncio.run(provider.aclose())


def test_openai_provider_streams_sse_and_retries_before_first_byte(monkeypatch) -> None:
    from router import providers

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(providers.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(providers.random, "uniform", lambda low, high: 1.0)
    calls = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.headers["accept"] == "text/event-stream"
        if calls["count"] == 1:
            return httpx.Response(503, text="busy")
        body = (
            'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})

    async def run() -> None:
        provider = OpenAICompatibleProvider(_openai_settings(upstream_max_retries=1))
        old_client = provider._client
        await old_client.aclose()
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        chunks = []
        try:
            async for chunk in provider.stream("strong-model", [{"role": "user", "content": "hi"}], tier="strong"):
                chunks.append(chunk)
        finally:
            await provider.aclose()
        assert "".join(chunk.content for chunk in chunks) == "Hello"
        final = chunks[-1]
        assert final.finish_reason == "stop"
        assert final.prompt_tokens == 4 and final.completion_tokens == 2

    asyncio.run(run())
    assert calls["count"] == 2
    assert len(sleeps) == 1


# ---- tier fallback -----------------------------------------------------

class FlakyTierProvider:
    name = "flaky"
    is_mock = True

    def __init__(self, fail_tiers: set[str], retryable: bool = True) -> None:
        self.fail_tiers = set(fail_tiers)
        self.retryable = retryable
        self.complete_calls: list[tuple[str, str | None]] = []
        self.stream_calls: list[tuple[str, str | None]] = []

    async def complete(self, model, messages, params=None, tier=None):
        self.complete_calls.append((model, tier))
        if tier in self.fail_tiers:
            raise ProviderError(f"{tier} tier failed", 502, retryable=self.retryable)
        return Completion(content=f"{tier} answer", prompt_tokens=10, completion_tokens=5, finish_reason="stop")

    async def stream(self, model, messages, params=None, tier=None):
        self.stream_calls.append((model, tier))
        if tier in self.fail_tiers:
            raise ProviderError(f"{tier} tier failed", 502, retryable=self.retryable)
        yield StreamChunk(content=f"{tier} ")
        yield StreamChunk(content="streamed answer")
        yield StreamChunk(finish_reason="stop", prompt_tokens=10, completion_tokens=5)

    async def aclose(self) -> None:
        return None


def test_tier_fallback_on_retryable_provider_error(settings) -> None:
    provider = FlakyTierProvider(fail_tiers={"strong"})
    fallback_settings = replace(settings, tier_fallback_enabled=True)
    service = RouterService(fallback_settings, provider=provider)
    app = create_app(fallback_settings, service=service)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": HARD}]
        })
        assert response.status_code == 200
        assert response.headers["x-router-route"] == "small"
        assert response.headers["x-router-model"] == "mock-small"
        assert response.headers["x-router-fallback-from"] == "mock-strong"
        body = response.json()
        assert body["model"] == "mock-small"
        assert body["choices"][0]["message"]["content"] == "small answer"
        assert body["router"]["fallback_used"] is True
        assert body["router"]["fallback_from_model"] == "mock-strong"
        assert body["router"]["route"] == "small"
        assert body["router"]["cost_saved_usd"] > 0
        stats = client.get("/stats").json()
        assert stats["fallback_calls"] == 1
        assert stats["recent"][0]["fallback_from"] == "mock-strong"
    assert provider.complete_calls == [("mock-strong", "strong"), ("mock-small", "small")]
    service.log.close()


def test_tier_fallback_skips_non_retryable_error_and_can_be_disabled(settings) -> None:
    provider = FlakyTierProvider(fail_tiers={"strong"}, retryable=False)
    fallback_settings = replace(settings, tier_fallback_enabled=True)
    service = RouterService(fallback_settings, provider=provider)
    app = create_app(fallback_settings, service=service)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": HARD}]
        })
        assert response.status_code == 502
        assert response.json()["error"]["type"] == "upstream_error"
    assert provider.complete_calls == [("mock-strong", "strong")]
    service.log.close()

    provider2 = FlakyTierProvider(fail_tiers={"strong"})
    service2 = RouterService(settings, provider=provider2)  # fallback disabled by default
    app2 = create_app(settings, service=service2)
    with TestClient(app2) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": HARD}]
        })
        assert response.status_code == 502
    assert provider2.complete_calls == [("mock-strong", "strong")]
    service2.log.close()


def test_streaming_tier_fallback(settings) -> None:
    provider = FlakyTierProvider(fail_tiers={"strong"})
    fallback_settings = replace(settings, tier_fallback_enabled=True)
    service = RouterService(fallback_settings, provider=provider)
    app = create_app(fallback_settings, service=service)
    with TestClient(app) as client:
        body = {"model": "auto", "messages": [{"role": "user", "content": HARD}], "stream": True}
        with _stream_post(client, body) as response:
            assert response.status_code == 200
            assert response.headers["x-router-route"] == "small"
            assert response.headers["x-router-model"] == "mock-small"
            assert response.headers["x-router-fallback-from"] == "mock-strong"
            events, done = _read_sse(response)
        assert done is True
        assert _assembled(events) == "small streamed answer"
        final_router = events[-1]["router"]
        assert final_router["fallback_used"] is True
        assert final_router["fallback_from_model"] == "mock-strong"
        assert final_router["route"] == "small"
        stats = client.get("/stats").json()
        assert stats["fallback_calls"] == 1
        assert stats["cache"]["entries"] == 1
    assert provider.stream_calls == [("mock-strong", "strong"), ("mock-small", "small")]
    service.log.close()


# ---- Redis-backed cache ------------------------------------------------

class FakeRedis:
    """Small in-memory subset of redis-py used by RedisCacheBackend."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.lists: dict[str, list[str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.sets: dict[str, set[str]] = {}
        self.ttls: dict[str, int] = {}
        self.scan_calls = 0
        self.mget_calls = 0

    def hincrby(self, key, field, amount=1):
        bucket = self.hashes.setdefault(key, {})
        bucket[field] = str(int(bucket.get(field, "0")) + int(amount))
        return int(bucket[field])

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def get(self, key):
        return self.kv.get(key)

    def setex(self, key, ttl, value):
        self.kv[key] = value
        self.ttls[key] = ttl
        return True

    def delete(self, *keys):
        count = 0
        for key in keys:
            existed = False
            for store in (self.kv, self.hashes, self.lists, self.zsets, self.sets, self.ttls):
                if key in store:
                    del store[key]
                    existed = True
            count += int(existed)
        return count

    def mget(self, *keys):
        self.mget_calls += 1
        return [self.kv.get(key) for key in keys]

    def zadd(self, key, mapping):
        bucket = self.zsets.setdefault(key, {})
        added = 0
        for member, score in mapping.items():
            if member not in bucket:
                added += 1
            bucket[member] = float(score)
        return added

    def zrem(self, key, *members):
        bucket = self.zsets.get(key)
        if not bucket:
            return 0
        removed = 0
        for member in members:
            if member in bucket:
                del bucket[member]
                removed += 1
        if not bucket:
            self.zsets.pop(key, None)
        return removed

    def zcard(self, key):
        return len(self.zsets.get(key, {}))

    def zrange(self, key, start, end):
        ordered = sorted(self.zsets.get(key, {}).items(), key=lambda item: (item[1], item[0]))
        values = [member for member, _score in ordered]
        if end == -1:
            return values[start:]
        return values[start:end + 1]

    def zpopmin(self, key, count=1):
        bucket = self.zsets.get(key, {})
        ordered = sorted(bucket.items(), key=lambda item: (item[1], item[0]))[:count]
        for member, _score in ordered:
            bucket.pop(member, None)
        if not bucket:
            self.zsets.pop(key, None)
        return ordered

    def sadd(self, key, *members):
        bucket = self.sets.setdefault(key, set())
        added = sum(1 for member in members if member not in bucket)
        bucket.update(members)
        return added

    def srem(self, key, *members):
        bucket = self.sets.get(key)
        if not bucket:
            return 0
        removed = 0
        for member in members:
            if member in bucket:
                bucket.remove(member)
                removed += 1
        if not bucket:
            self.sets.pop(key, None)
        return removed

    def smembers(self, key):
        return set(self.sets.get(key, set()))

    def scard(self, key):
        return len(self.sets.get(key, set()))

    def lrange(self, key, start, end):
        values = self.lists.get(key, [])
        if end == -1:
            return list(values[start:])
        return list(values[start:end + 1])

    def lrem(self, key, count, value):
        values = self.lists.get(key)
        if not values:
            return 0
        removed = 0
        result: list[str] = []
        for item in values:
            if item == value and (count == 0 or removed < count):
                removed += 1
            else:
                result.append(item)
        if result:
            self.lists[key] = result
        else:
            self.lists.pop(key, None)
        return removed

    def rpush(self, key, *values):
        self.lists.setdefault(key, []).extend(values)
        return len(self.lists[key])

    def lpop(self, key):
        values = self.lists.get(key)
        if not values:
            return None
        item = values.pop(0)
        if not values:
            self.lists.pop(key, None)
        return item

    def llen(self, key):
        return len(self.lists.get(key, []))

    def scan_iter(self, match=None):
        self.scan_calls += 1
        keys = set(self.kv) | set(self.hashes) | set(self.lists) | set(self.zsets) | set(self.sets)
        for key in sorted(keys):
            if match is None or fnmatch.fnmatch(key, match):
                yield key


def _vector(index: int) -> list[float]:
    vector = [0.0] * 8
    vector[index] = 1.0
    return vector


def test_redis_cache_hit_miss_expiry_eviction_and_groups() -> None:
    fake = FakeRedis()
    clock = [100.0]
    backend = RedisCacheBackend(
        threshold=0.86,
        ttl_seconds=10.0,
        max_entries=2,
        dim=8,
        key_prefix="test:cache",
        clock=lambda: clock[0],
        client=fake,
    )

    def put(index: int, text: str, answer: str) -> None:
        vector = _vector(index)
        backend.put(
            "auto|strong=v1", "{}", vector, {"answer": answer},
            guard=cache_guard(text), prompt=text, lexical_embedding=hash_embed(text, dim=64),
        )

    def lookup(index: int, text: str, namespace: str = "auto|strong=v1"):
        return backend.lookup(
            namespace, "{}", _vector(index),
            guard=cache_guard(text), lexical_embedding=hash_embed(text, dim=64),
        )

    assert lookup(0, "alpha one") is None
    put(0, "alpha one", "A")
    hit = lookup(0, "alpha one")
    assert hit is not None and hit.payload["answer"] == "A" and hit.similarity == pytest.approx(1.0)
    assert lookup(0, "alpha one", namespace="auto|strong=v2") is None
    assert lookup(0, "alpha two") is None  # content-token guard blocks a different prompt

    # Expiry is driven by the clock and removes the entry from the LRU list.
    clock[0] += 11.0
    assert lookup(0, "alpha one") is None
    stats = backend.stats()
    assert stats["entries"] == 0 and stats["expirations"] >= 1

    # Global LRU capacity: insert A, B; C evicts A; B is refreshed; D evicts C.
    put(0, "alpha one", "A")
    put(1, "beta two", "B")
    put(2, "gamma three", "C")
    assert backend.stats()["entries"] == 2
    assert lookup(0, "alpha one") is None
    assert lookup(1, "beta two").payload["answer"] == "B"
    put(3, "delta four", "D")
    assert lookup(2, "gamma three") is None
    assert lookup(1, "beta two").payload["answer"] == "B"
    assert lookup(3, "delta four").payload["answer"] == "D"
    scans_before_stats = fake.scan_calls
    stats = backend.stats()
    assert fake.scan_calls == scans_before_stats  # /stats must not SCAN the keyspace
    assert stats["backend"] == "redis"
    assert stats["entries"] == 2 and stats["capacity"] == 2
    assert stats["evictions"] == 2
    assert stats["stores"] == 5
    assert stats["buckets"] == 2

    backend.clear()
    stats = backend.stats()
    assert stats["entries"] == 0 and stats["buckets"] == 0
    assert stats["hits"] == 0 and stats["misses"] == 0
    assert lookup(1, "beta two") is None


def test_cache_backend_factory_defaults_to_memory_and_validates() -> None:
    settings = Settings(cache_embedding_dim=64)
    memory = make_cache_backend(settings, 64)
    assert isinstance(memory, SemanticCache) and memory.stats()["entries"] == 0
    fake = FakeRedis()
    redis_settings = Settings(cache_backend="redis", cache_embedding_dim=8)
    backend = make_cache_backend(redis_settings, 8, client=fake)
    assert isinstance(backend, RedisCacheBackend)
    with pytest.raises(ValueError):
        make_cache_backend(Settings(cache_backend="bogus"), 64)


# ---- cache namespace ---------------------------------------------------

def test_cache_namespace_includes_active_models_and_embedder(settings) -> None:
    async def run() -> None:
        shared_cache = SemanticCache(threshold=0.86, ttl_seconds=60.0, max_entries=16, dim=512)
        provider = FlakyTierProvider(fail_tiers=set())
        service1 = RouterService(settings, provider=provider, cache=shared_cache)
        body = {"model": "auto", "messages": [{"role": "user", "content": SIMPLE}]}
        first, headers = await service1.complete(body)
        assert headers["x-router-cache"] == "MISS" and first["router"]["cache_hit"] is False
        second, headers = await service1.complete(body)
        assert headers["x-router-cache"] == "HIT" and second["router"]["cache_hit"] is True
        calls_after_service1 = len(provider.complete_calls)
        service1.log.close()

        # Same shared cache, but a different strong model: must not reuse entries.
        changed = replace(settings, strong_model="mock-strong-v2")
        service2 = RouterService(changed, provider=provider, cache=shared_cache)
        third, headers = await service2.complete(body)
        assert headers["x-router-cache"] == "MISS" and third["router"]["cache_hit"] is False
        assert len(provider.complete_calls) == calls_after_service1 + 1
        service2.log.close()

    asyncio.run(run())


def test_cache_namespace_changes_with_embedder(settings) -> None:
    async def run() -> None:
        provider = FlakyTierProvider(fail_tiers=set())
        shared_cache = SemanticCache(threshold=0.86, ttl_seconds=60.0, max_entries=16, dim=512)
        service1 = RouterService(settings, provider=provider, cache=shared_cache)
        body = {"model": "auto", "messages": [{"role": "user", "content": SIMPLE}]}
        await service1.complete(body)
        service1.log.close()
        # A different embedder name uses different embedder.dim, so use a matching cache.
        cache2 = SemanticCache(threshold=0.86, ttl_seconds=60.0, max_entries=16, dim=384)
        service2 = RouterService(
            settings, provider=provider, cache=cache2, embedder=HashEmbedder(dim=384)
        )
        response, headers = await service2.complete(body)
        assert headers["x-router-cache"] == "MISS"
        assert response["router"]["cache_hit"] is False
        service2.log.close()

    asyncio.run(run())


# ---- admin auth and request size limit ---------------------------------

def test_admin_api_key_protects_stats_and_cache_clear(settings) -> None:
    factory = make_client(settings)
    with factory(admin_api_key="s3cret-key") as client:
        for headers in ({}, {"x-admin-key": "wrong"}, {"authorization": "Bearer wrong"}):
            stats = client.get("/stats", headers=headers)
            assert stats.status_code == 401
            assert stats.json()["error"]["type"] == "authentication_error"
            assert stats.headers.get("www-authenticate") == "Bearer"
            cleared = client.post("/admin/cache/clear", headers=headers)
            assert cleared.status_code == 401
        assert client.get("/stats", headers={"x-admin-key": "s3cret-key"}).status_code == 200
        assert client.get("/stats", headers={"authorization": "Bearer s3cret-key"}).status_code == 200
        assert client.post("/admin/cache/clear", headers={"x-admin-key": "s3cret-key"}).status_code == 200
        # Non-admin routes stay open.
        assert client.get("/health").status_code == 200


def test_max_request_bytes_returns_413_json(settings) -> None:
    factory = make_client(settings)
    with factory(max_request_bytes=512) as client:
        small = client.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": SIMPLE}]
        })
        assert small.status_code == 200
        large = client.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": "x" * 600}]
        })
        assert large.status_code == 413
        payload = large.json()
        assert payload["error"]["type"] == "invalid_request_error"
        assert "512" in payload["error"]["message"]
        # Streaming requests use the same limit.
        stream_large = client.post("/v1/chat/completions", json={
            "model": "auto", "stream": True,
            "messages": [{"role": "user", "content": "x" * 600}],
        })
        assert stream_large.status_code == 413


def test_max_request_bytes_zero_disables_limit(settings) -> None:
    factory = make_client(settings)
    with factory(max_request_bytes=0) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": "x" * 5000}]
        })
        assert response.status_code == 200


def test_413_response_keeps_cors_headers(settings) -> None:
    factory = make_client(settings)
    with factory(max_request_bytes=100) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "x" * 300}]},
            headers={"Origin": "https://example.test"},
        )
        assert response.status_code == 413
        assert response.headers.get("access-control-allow-origin") == "*"


def test_redis_cache_batches_lookup_and_deduplicates() -> None:
    fake = FakeRedis()
    clock = [100.0]
    backend = RedisCacheBackend(
        threshold=0.5,
        ttl_seconds=10.0,
        max_entries=10,
        dim=8,
        key_prefix="test:batch",
        clock=lambda: clock[0],
        strict_guard=False,
        client=fake,
    )
    backend.put(
        "auto|strong=v1", "{}", _vector(0), {"answer": "A"},
        guard=cache_guard("alpha beta gamma delta"), prompt="alpha beta gamma delta",
    )
    backend.put(
        "auto|strong=v1", "{}", _vector(1), {"answer": "B"},
        guard=cache_guard("one two three four five"), prompt="one two three four five",
    )
    assert backend.stats()["entries"] == 2 and backend.stats()["buckets"] == 1
    fake.mget_calls = 0
    for _ in range(5):
        hit = backend.lookup(
            "auto|strong=v1", "{}", _vector(0), guard=cache_guard("alpha beta gamma delta")
        )
        assert hit is not None and hit.payload["answer"] == "A"
    # One MGET per lookup, and concurrent-looking repeated hits keep one copy.
    assert fake.mget_calls == 5
    assert fake.zcard("test:batch:lru") == 2
    scope_keys = [key for key in fake.sets if ":scope:" in key]
    assert len(scope_keys) == 1 and len(fake.smembers(scope_keys[0])) == 2
    # Expiry removes keys from both the LRU sorted set and the scope set.
    clock[0] += 20.0
    assert backend.lookup(
        "auto|strong=v1", "{}", _vector(0), guard=cache_guard("alpha beta gamma delta")
    ) is None
    stats = backend.stats()
    assert stats["entries"] == 0 and stats["buckets"] == 0
    assert stats["expirations"] >= 2
    assert fake.scan_calls == 0


def test_threshold_header_gating_and_cache_namespace(settings) -> None:
    factory = make_client(settings)
    body = {"model": "auto", "messages": [{"role": "user", "content": SIMPLE}]}
    with factory(admin_api_key="s3cret-key") as client:
        blocked = client.post("/v1/chat/completions", json=body, headers={"x-router-threshold": "0.2"})
        assert blocked.status_code == 403
        allowed = client.post(
            "/v1/chat/completions", json=body,
            headers={"x-router-threshold": "0.2", "x-admin-key": "s3cret-key"},
        )
        assert allowed.status_code == 200
    with factory(admin_api_key="s3cret-key", allow_threshold_header=True) as client:
        allowed = client.post("/v1/chat/completions", json=body, headers={"x-router-threshold": "0.2"})
        assert allowed.status_code == 200
    with factory(allow_threshold_header=False) as client:
        blocked = client.post("/v1/chat/completions", json=body, headers={"x-router-threshold": "0.2"})
        assert blocked.status_code == 403

    async def run() -> None:
        provider = FlakyTierProvider(fail_tiers=set())
        shared_cache = SemanticCache(threshold=0.86, ttl_seconds=60.0, max_entries=16, dim=512)
        service = RouterService(settings, provider=provider, cache=shared_cache)
        namespace_a = service._cache_namespace("auto", threshold=0.9)
        namespace_b = service._cache_namespace("auto", threshold=0.2)
        assert namespace_a != namespace_b
        assert "router=baseline" in namespace_a and "threshold=0.9000" in namespace_a
        first, _ = await service.complete(body, router_threshold=0.9)
        second, headers = await service.complete(body, router_threshold=0.2)
        assert first["router"]["cache_hit"] is False
        assert headers["x-router-cache"] == "MISS" and second["router"]["cache_hit"] is False
        service.log.close()

    asyncio.run(run())


def test_provider_stream_error_event_and_transport_failure() -> None:
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider._parse_stream_event(
            '{"error": {"message": "server error", "type": "server_error"}}'
        )

    class BrokenResponse:
        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"ok"}}]}'
            yield ""
            raise httpx.ReadError("connection dropped")

        async def aclose(self):
            return None

    async def run() -> None:
        captured: dict = {}

        async def fake_open(url, payload, headers):
            captured["payload"] = payload
            return BrokenResponse()

        provider = OpenAICompatibleProvider(_openai_settings(stream_include_usage=False))
        provider._open_stream = fake_open
        chunks = []
        try:
            with pytest.raises(ProviderError):
                async for chunk in provider.stream(
                    "strong-model", [{"role": "user", "content": "hi"}], tier="strong"
                ):
                    chunks.append(chunk)
            assert "stream_options" not in captured["payload"]
            assert len(chunks) == 1
        finally:
            await provider.aclose()

    asyncio.run(run())


def test_provider_stream_include_usage_and_zero_completion_tokens() -> None:
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 0},
            },
        )

    async def run() -> None:
        provider = OpenAICompatibleProvider(_openai_settings(stream_include_usage=True))
        old_client = provider._client
        await old_client.aclose()
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            completion = await provider.complete(
                "strong-model", [{"role": "user", "content": "hi"}], tier="strong"
            )
            assert completion.completion_tokens == 0
        finally:
            await provider.aclose()

    asyncio.run(run())
    # include_usage is sent as an optional stream option.
    async def stream_handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        body = (
            'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})

    async def run_stream() -> None:
        provider = OpenAICompatibleProvider(_openai_settings(stream_include_usage=True))
        old_client = provider._client
        await old_client.aclose()
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(stream_handler))
        try:
            async for _chunk in provider.stream(
                "strong-model", [{"role": "user", "content": "hi"}], tier="strong"
            ):
                pass
        finally:
            await provider.aclose()

    asyncio.run(run_stream())
    assert captured[-1].get("stream_options") == {"include_usage": True}


def test_stream_chunks_closes_upstream_iterator() -> None:
    class TrackingIterator:
        def __init__(self) -> None:
            self.yielded = False
            self.closed = False

        async def __anext__(self):
            if not self.yielded:
                self.yielded = True
                return StreamChunk(content="x")
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.closed = True

    async def run() -> None:
        iterator = TrackingIterator()
        generator = RouterService._stream_chunks(None, iterator)
        first = await anext(generator)
        assert first.content == "x"
        await generator.aclose()
        assert iterator.closed is True

        iterator2 = TrackingIterator()
        chunks = [chunk async for chunk in RouterService._stream_chunks(None, iterator2)]
        assert [chunk.content for chunk in chunks] == ["x"]
        assert iterator2.closed is True

    asyncio.run(run())
