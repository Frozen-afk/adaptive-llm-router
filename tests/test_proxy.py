"""Integration tests for the OpenAI-compatible proxy, cache, router and stats."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from router.app import create_app
from router.providers import ProviderError
from router.service import RouterService
from tests.conftest import make_client

SIMPLE = "What is the capital of France?"
PARAPHRASE = "What's the capital city of France?"
ENTITY_SWAP = "What is the capital of Germany?"
HARD = (
    "Design a rate limiter for a public API that allows 100 requests per minute per user "
    "across three servers. Compare token bucket and sliding window, and explain the trade-offs."
)


def chat(client: TestClient, prompt: str, model: str = "auto", **extra):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], **extra}
    return client.post("/v1/chat/completions", json=body)


def test_health_and_models(client: TestClient) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["provider"] == "mock"
    assert health["offline"] is True
    assert health["router_backend"] == "baseline"
    assert health["models"] == {"auto": "auto", "small": "mock-small", "strong": "mock-strong"}

    models = client.get("/v1/models").json()
    assert models["object"] == "list"
    assert [item["id"] for item in models["data"]] == ["auto", "mock-small", "mock-strong"]


def test_auto_simple_request_routes_to_small_and_logs(client: TestClient) -> None:
    response = chat(client, SIMPLE)
    assert response.status_code == 200
    assert response.headers["x-router-cache"] == "MISS"
    assert response.headers["x-router-route"] == "small"
    assert response.headers["x-router-model"] == "mock-small"
    assert float(response.headers["x-router-latency-ms"]) >= 0.0

    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == "mock-small"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Paris is the capital of France."}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    assert body["usage"]["total_tokens"] > 0

    router = body["router"]
    assert router["cache_hit"] is False
    assert router["route"] == "small"
    assert router["difficulty"] == "simple"
    assert router["domain"] == "factual"
    assert router["router_backend"] == "baseline"
    assert router["hard_probability"] < 0.5
    assert router["routing_ms"] >= 0.0
    assert router["estimated_cost_usd"] > 0.0
    assert router["always_frontier_cost_usd"] > router["estimated_cost_usd"]
    assert router["cost_saved_usd"] == pytest.approx(
        router["always_frontier_cost_usd"] - router["estimated_cost_usd"], rel=1e-9, abs=1e-12
    )
    assert router["provider"] == "mock"


def test_hard_request_routes_to_strong_model(client: TestClient) -> None:
    response = chat(client, HARD)
    assert response.status_code == 200
    assert response.headers["x-router-route"] == "strong"
    assert response.headers["x-router-model"] == "mock-strong"

    body = response.json()
    router = body["router"]
    assert body["model"] == "mock-strong"
    assert router["difficulty"] == "hard"
    assert router["domain"] == "reasoning"
    assert router["hard_probability"] >= 0.5
    assert router["cost_saved_usd"] == 0.0
    assert "Token bucket" in body["choices"][0]["message"]["content"]
    assert router["estimated_cost_usd"] == pytest.approx(router["always_frontier_cost_usd"])


def test_exact_repeat_is_a_cache_hit_without_provider_call(client: TestClient, app) -> None:
    first = chat(client, SIMPLE)
    assert first.status_code == 200
    calls_after_first = app.state.service.provider.calls

    second = chat(client, SIMPLE)
    assert second.status_code == 200
    assert second.headers["x-router-cache"] == "HIT"
    assert second.headers["x-router-route"] == "cache"
    assert second.headers["x-router-model"] == "mock-small"
    assert app.state.service.provider.calls == calls_after_first

    body = second.json()
    assert body["id"] != first.json()["id"]
    assert body["choices"] == first.json()["choices"]
    assert body["usage"] == first.json()["usage"]
    router = body["router"]
    assert router["cache_hit"] is True
    assert router["route"] == "cache"
    assert router["cache_similarity"] == pytest.approx(1.0, abs=1e-4)
    assert router["cache_age_seconds"] >= 0.0
    assert router["difficulty"] == "simple"
    assert router["domain"] == "factual"
    assert router["estimated_cost_usd"] == 0.0
    assert router["cost_saved_usd"] > 0.0
    assert router["always_frontier_cost_usd"] > 0.0

    stats = client.get("/stats").json()
    assert stats["total_requests"] == 2
    assert stats["auto_requests"] == 2
    assert stats["cache_hits"] == 1
    assert stats["cache_hit_rate"] == 0.5
    assert stats["cost_saved_usd"] > 0.0
    assert stats["cache"]["entries"] == 1


def test_paraphrase_hits_but_entity_swap_does_not(client: TestClient, app) -> None:
    assert chat(client, SIMPLE).status_code == 200
    calls = app.state.service.provider.calls

    paraphrase = chat(client, PARAPHRASE)
    assert paraphrase.status_code == 200
    assert paraphrase.headers["x-router-cache"] == "HIT"
    assert paraphrase.json()["router"]["cache_similarity"] >= 0.86
    assert paraphrase.json()["choices"][0]["message"]["content"] == "Paris is the capital of France."
    assert app.state.service.provider.calls == calls

    swapped = chat(client, ENTITY_SWAP)
    assert swapped.status_code == 200
    assert swapped.headers["x-router-cache"] == "MISS"
    assert swapped.json()["router"]["cache_hit"] is False
    assert swapped.json()["choices"][0]["message"]["content"] == "Berlin is the capital of Germany."
    assert app.state.service.provider.calls == calls + 1


def test_generation_params_are_part_of_cache_scope(client: TestClient) -> None:
    assert chat(client, SIMPLE, temperature=0).headers["x-router-cache"] == "MISS"
    assert chat(client, SIMPLE, temperature=0.7).headers["x-router-cache"] == "MISS"
    assert chat(client, SIMPLE, temperature=0.7).headers["x-router-cache"] == "HIT"
    assert chat(client, SIMPLE, temperature=0).headers["x-router-cache"] == "HIT"


def test_cache_bypass_header_skips_lookup_and_store(client: TestClient, app) -> None:
    headers = {"x-router-cache": "off"}
    body = {"model": "auto", "messages": [{"role": "user", "content": SIMPLE}]}
    first = client.post("/v1/chat/completions", json=body, headers=headers)
    second = client.post("/v1/chat/completions", json=body, headers=headers)
    assert first.headers["x-router-cache"] == "BYPASS"
    assert second.headers["x-router-cache"] == "BYPASS"
    assert first.headers["x-router-route"] == "small"
    assert first.json()["router"]["cache_hit"] is False
    assert app.state.service.provider.calls == 2
    assert client.get("/stats").json()["cache"]["entries"] == 0

    assert chat(client, SIMPLE).headers["x-router-cache"] == "MISS"
    assert chat(client, SIMPLE).headers["x-router-cache"] == "HIT"


def test_explicit_model_bypasses_routing_and_cache(client: TestClient, app) -> None:
    first = chat(client, SIMPLE, model="mock-strong")
    second = chat(client, SIMPLE, model="mock-strong")
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers["x-router-cache"] == "BYPASS"
    assert second.headers["x-router-cache"] == "BYPASS"
    assert first.headers["x-router-route"] == "passthrough"
    assert first.json()["model"] == "mock-strong"
    router = first.json()["router"]
    assert router["cache_hit"] is False
    assert router["routed_model"] == "mock-strong"
    assert router["route"] == "passthrough"
    assert router["routing_ms"] == 0.0
    assert router["cost_saved_usd"] == 0.0
    assert router["estimated_cost_usd"] == router["always_frontier_cost_usd"]
    assert app.state.service.provider.calls == 2

    # Explicit calls must not populate the auto cache.
    assert chat(client, SIMPLE).headers["x-router-cache"] == "MISS"


def test_admin_clear_cache(client: TestClient) -> None:
    assert chat(client, SIMPLE).headers["x-router-cache"] == "MISS"
    assert chat(client, SIMPLE).headers["x-router-cache"] == "HIT"
    cleared = client.post("/admin/cache/clear")
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is True
    assert cleared.json()["cache"]["entries"] == 0
    assert chat(client, SIMPLE).headers["x-router-cache"] == "MISS"


def test_stats_shape_and_recent_order(client: TestClient) -> None:
    chat(client, SIMPLE)
    chat(client, SIMPLE)
    chat(client, HARD)
    chat(client, SIMPLE, model="mock-strong")
    stats = client.get("/stats").json()

    assert stats["total_requests"] == 4
    assert stats["auto_requests"] == 3
    assert stats["passthrough_requests"] == 1
    assert stats["cache_hits"] == 1
    assert stats["cache_hit_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert stats["latency_p50_ms"] is not None
    assert stats["latency_p95_ms"] >= stats["latency_p50_ms"]
    assert stats["routing_p50_ms"] is not None
    assert stats["routing_p95_ms"] >= stats["routing_p50_ms"]
    assert stats["always_frontier_cost_usd"] >= stats["total_cost_usd"]
    assert stats["cost_saved_usd"] == pytest.approx(
        stats["always_frontier_cost_usd"] - stats["total_cost_usd"], abs=1e-7
    )
    assert {item["route"] for item in stats["by_route"]} == {"small", "strong", "cache", "passthrough"}
    assert len(stats["recent"]) == 4
    assert stats["recent"][0]["route"] == "passthrough"  # newest first
    assert stats["provider"]["offline"] is True
    assert stats["router"]["backend"] == "baseline"
    assert "cache" in stats and "pricing" in stats


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "user", "content": "hi"}]},
        {"model": "auto"},
        {"model": "auto", "messages": []},
        {"model": "auto", "messages": [{"role": "user", "content": "   "}]},
        {"model": "auto", "messages": [{"role": "user"}]},
        {"model": "auto", "messages": [{"content": "hi"}]},
        {"model": "auto", "messages": ["hi"]},
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": "true"},
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}]},
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "n": 2},
    ],
)
def test_validation_errors_use_openai_error_shape(client: TestClient, body: dict) -> None:
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    payload = response.json()
    assert "error" in payload
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["message"]


def test_invalid_json_returns_400(client: TestClient) -> None:
    response = client.post("/v1/chat/completions", content="{not json", headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_multimodal_text_parts_and_multi_turn_messages(client: TestClient) -> None:
    body = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "You are a concise tutor."},
            {"role": "user", "content": [{"type": "text", "text": SIMPLE}]},
        ],
    }
    first = client.post("/v1/chat/completions", json=body)
    assert first.status_code == 200
    assert first.headers["x-router-cache"] == "MISS"
    assert first.json()["choices"][0]["message"]["content"] == "Paris is the capital of France."
    second = client.post("/v1/chat/completions", json=body)
    assert second.headers["x-router-cache"] == "HIT"

    # A different system prompt must not reuse the cached answer.
    body["messages"][0]["content"] = "You are a verbose lecturer."
    third = client.post("/v1/chat/completions", json=body)
    assert third.headers["x-router-cache"] == "MISS"


def test_openai_python_client_works_and_exposes_router_fields(client: TestClient) -> None:
    async def run() -> None:
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver/v1") as http_client:
            sdk = AsyncOpenAI(api_key="test-key", base_url="http://testserver/v1", http_client=http_client)
            first = await sdk.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": SIMPLE}],
            )
            assert first.choices[0].message.content == "Paris is the capital of France."
            assert first.usage.total_tokens > 0
            router = getattr(first, "router", None) or (first.model_extra or {}).get("router")
            assert router["cache_hit"] is False

            raw = await sdk.chat.completions.with_raw_response.create(
                model="auto",
                messages=[{"role": "user", "content": SIMPLE}],
            )
            assert raw.headers["x-router-cache"] == "HIT"
            parsed = raw.parse()
            router = getattr(parsed, "router", None) or (parsed.model_extra or {}).get("router")
            assert router["cache_hit"] is True
            assert parsed.choices[0].message.content == "Paris is the capital of France."

    asyncio.run(run())


def test_cache_disabled_setting_routes_without_storing(settings) -> None:
    client_factory = make_client(settings)
    with client_factory(cache_enabled=False) as client:
        first = chat(client, SIMPLE)
        second = chat(client, SIMPLE)
        assert first.headers["x-router-cache"] == "BYPASS"
        assert second.headers["x-router-cache"] == "BYPASS"
        assert first.headers["x-router-route"] == "small"
        assert first.json()["router"]["route"] == "small"
        assert second.json()["router"]["cache_hit"] is False
        stats = client.get("/stats").json()
        assert stats["cache_hits"] == 0
        assert stats["cache"]["entries"] == 0


def test_provider_failure_maps_to_502(settings) -> None:
    class FailingProvider:
        name = "failing"
        is_mock = True

        async def complete(self, model, messages, params=None, tier=None):
            raise ProviderError("upstream is down", 502)

        async def aclose(self):
            return None

    service = RouterService(settings, provider=FailingProvider())
    app = create_app(settings, service=service)
    with TestClient(app) as client:
        response = chat(client, SIMPLE)
        assert response.status_code == 502
        assert response.json()["error"]["type"] == "upstream_error"
        assert "upstream is down" in response.json()["error"]["message"]
    service.log.close()


def test_static_pages_are_served(client: TestClient) -> None:
    demo = client.get("/")
    dashboard = client.get("/dashboard")
    assert demo.status_code == 200
    assert dashboard.status_code == 200
    assert "text/html" in demo.headers["content-type"]
    assert "text/html" in dashboard.headers["content-type"]
    assert "Adaptive LLM Router" in demo.text
    assert "Adaptive LLM Router" in dashboard.text


def test_database_summary_handles_empty_stats(client: TestClient) -> None:
    stats = client.get("/stats").json()
    assert stats["total_requests"] == 0
    assert stats["cache_hit_rate"] == 0.0
    assert stats["latency_p50_ms"] is None
    assert stats["routing_p50_ms"] is None
    assert stats["recent"] == []
