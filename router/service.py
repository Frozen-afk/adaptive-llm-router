"""Request pipeline: validate, cache lookup, route, call provider, cost, log."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import secrets
import time
from dataclasses import replace
from pathlib import Path
from typing import AsyncIterator

from .cache import CacheBackend
from .classifier import Router
from .config import Settings
from .embeddings import Embedder, make_embedder
from .features import cache_guard_messages, estimate_tokens, hash_embed
from .providers import ProviderError, StreamChunk, make_provider
from .redis_cache import make_cache_backend
from .storage import RequestLog

logger = logging.getLogger(__name__)

PASSTHROUGH_FIELDS = (
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "stop",
    "presence_penalty", "frequency_penalty", "seed", "response_format",
)
CACHE_BYPASS_VALUES = {"off", "bypass", "false", "0", "no"}


class RequestError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
        return "\n".join(parts)
    if isinstance(content, (int, float)):
        return str(content)
    raise RequestError("message content must be text")


def normalize_messages(raw_messages) -> list[dict]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise RequestError("messages must be a non-empty list")
    normalized: list[dict] = []
    for index, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise RequestError(f"messages[{index}] must be an object")
        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise RequestError(f"messages[{index}].role is required")
        normalized.append({"role": role.strip(), "content": _content_to_text(message.get("content"))})
    if not any(message["content"].strip() for message in normalized):
        raise RequestError("messages must contain non-empty text")
    return normalized


def load_prices(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    prices: dict[str, dict[str, float]] = {}
    for model, entry in data.items():
        if not isinstance(entry, dict):
            continue
        prices[str(model)] = {
            "input_per_million": float(entry.get("input_per_million", 0.0)),
            "output_per_million": float(entry.get("output_per_million", 0.0)),
        }
    return prices


def _stream_pieces(content: str) -> list[str]:
    pieces = re.findall(r"\S+\s*", content)
    if not pieces and content:
        pieces = [content]
    return pieces


class RouterService:
    def __init__(
        self,
        settings: Settings,
        provider=None,
        log: RequestLog | None = None,
        cache: CacheBackend | None = None,
        router: Router | None = None,
        prices: dict[str, dict[str, float]] | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider if provider is not None else make_provider(settings)
        self.log = log if log is not None else RequestLog(settings.db_path)
        self.embedder = embedder if embedder is not None else make_embedder(settings)
        self.cache = cache if cache is not None else make_cache_backend(
            settings,
            self.embedder.dim,
            strict_guard=self.embedder.name != "onnx",
        )
        self.router = router if router is not None else Router(settings)
        self.prices = prices if prices is not None else load_prices(settings.pricing_path)

    # ---- cost ---------------------------------------------------------
    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        price = self.prices.get(model, {"input_per_million": 0.0, "output_per_million": 0.0})
        return (
            prompt_tokens * price["input_per_million"] + completion_tokens * price["output_per_million"]
        ) / 1_000_000.0

    # ---- helpers ------------------------------------------------------
    @staticmethod
    def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
        return {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        }

    @staticmethod
    def _response(completion_id: str, created: int, model: str, content: str, finish_reason: str, usage: dict, router: dict) -> dict:
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
            "router": router,
        }

    @staticmethod
    def _chunk_payload(
        completion_id: str,
        created: int,
        model: str,
        delta: dict,
        finish_reason: str | None = None,
        usage: dict | None = None,
        router: dict | None = None,
    ) -> dict:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage is not None:
            payload["usage"] = usage
        if router is not None:
            payload["router"] = router
        return payload

    @staticmethod
    def _sse(payload: dict) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"

    @staticmethod
    def _headers(
        route: str,
        model: str,
        cache_hit: bool,
        routing_ms: float,
        latency_ms: float | None = None,
        cache_allowed: bool = True,
        fallback_from: str | None = None,
    ) -> dict[str, str]:
        if cache_hit:
            cache_state = "HIT"
        elif route == "passthrough" or not cache_allowed:
            cache_state = "BYPASS"
        else:
            cache_state = "MISS"
        headers = {
            "x-router-cache": cache_state,
            "x-router-route": route,
            "x-router-model": model,
            "x-router-routing-ms": f"{routing_ms:.3f}",
        }
        if latency_ms is not None:
            headers["x-router-latency-ms"] = f"{latency_ms:.3f}"
        if fallback_from:
            headers["x-router-fallback-from"] = fallback_from
        return headers

    async def _log(self, record: dict) -> None:
        # SQLite writes are blocking; keep them off the event loop.
        await asyncio.to_thread(self.log.record, record)

    def _cache_namespace(self, requested_model: str, threshold: float | None = None) -> str:
        # Active model IDs, router backend, effective threshold and embedder are
        # part of the namespace so changing a deployment's setup or a per-request
        # threshold cannot reuse answers cached under the old setup (important
        # for a shared Redis backend).
        effective_threshold = self.router.threshold if threshold is None else float(threshold)
        return (
            f"{requested_model}|small={self.settings.small_model}"
            f"|strong={self.settings.strong_model}|embedder={self.embedder.name}"
            f"|router={self.router.backend.name}|threshold={effective_threshold:.4f}"
        )

    def _parse_request(
        self,
        body: dict,
        router_threshold: float | None = None,
    ) -> tuple[str, list[dict], dict, str]:
        if router_threshold is not None and not 0.0 <= float(router_threshold) <= 1.0:
            raise RequestError("x-router-threshold must be between 0 and 1.")
        if not isinstance(body, dict):
            raise RequestError("Request body must be a JSON object")
        stream = body.get("stream", False)
        if stream is not None and not isinstance(stream, bool):
            raise RequestError("stream must be a boolean.")
        if body.get("tools") or body.get("functions"):
            raise RequestError("Tool calling is not supported by this proxy.")
        n = body.get("n", 1)
        if n not in (None, 1):
            raise RequestError("Only n=1 is supported.")
        requested_model = body.get("model")
        if not isinstance(requested_model, str) or not requested_model.strip():
            raise RequestError("model is required")
        requested_model = requested_model.strip()
        messages = normalize_messages(body.get("messages"))
        params = {field: body[field] for field in PASSTHROUGH_FIELDS if body.get(field) is not None}
        params_key = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
        return requested_model, messages, params, params_key

    async def _lookup_cache(
        self,
        namespace: str,
        params_key: str,
        messages: list[dict],
        cache_text: str,
    ):
        def lookup_sync():
            embedding = self.embedder.embed(cache_text)
            lexical_embedding = (
                embedding if self.embedder.name == "hash" else hash_embed(cache_text, 512)
            )
            # Anchors come from every message (system and earlier turns included).
            guard = cache_guard_messages(messages)
            hit = self.cache.lookup(namespace, params_key, embedding, guard, lexical_embedding)
            return embedding, lexical_embedding, guard, hit

        return await asyncio.to_thread(lookup_sync)

    def _cache_hit_context(self, payload: dict, hit, routing_ms: float):
        prompt_tokens = int(payload["prompt_tokens"])
        completion_tokens = int(payload["completion_tokens"])
        frontier_cost = self.estimate_cost(self.settings.strong_model, prompt_tokens, completion_tokens)
        saved = max(0.0, frontier_cost)
        usage = self._usage(prompt_tokens, completion_tokens)
        router_meta = {
            "cache_hit": True,
            "cache_similarity": round(float(hit.similarity), 4),
            "cache_age_seconds": round(float(hit.age_seconds), 3),
            "route": "cache",
            "routed_model": payload["model"],
            "router_backend": payload["router_backend"],
            "threshold": payload["threshold"],
            "hard_probability": payload["hard_probability"],
            "difficulty": payload["difficulty"],
            "domain": payload["domain"],
            "domain_confidence": payload["domain_confidence"],
            "routing_ms": round(routing_ms, 3),
            "estimated_cost_usd": 0.0,
            "always_frontier_cost_usd": frontier_cost,
            "cost_saved_usd": saved,
            "provider": self.provider.name,
            "fallback_used": bool(payload.get("fallback_used", False)),
            "fallback_from_model": payload.get("fallback_from_model"),
        }
        return router_meta, usage, prompt_tokens, completion_tokens, frontier_cost, saved

    async def _complete_with_fallback(self, decision, messages: list[dict], params: dict):
        try:
            completion = await self.provider.complete(decision.model, messages, params, tier=decision.tier)
            return decision, completion, None
        except ProviderError as exc:
            if not (self.settings.tier_fallback_enabled and getattr(exc, "retryable", False)):
                raise
            fallback_from = decision.model
            alt_tier = "small" if decision.tier == "strong" else "strong"
            alt_model = self.settings.small_model if alt_tier == "small" else self.settings.strong_model
            completion = await self.provider.complete(alt_model, messages, params, tier=alt_tier)
            return replace(decision, tier=alt_tier, model=alt_model), completion, fallback_from

    async def _open_provider_stream(self, decision, messages: list[dict], params: dict):
        try:
            iterator = self.provider.stream(decision.model, messages, params, tier=decision.tier)
            first_chunk = await anext(iterator, None)
            return decision, iterator, first_chunk, None
        except ProviderError as exc:
            if not (self.settings.tier_fallback_enabled and getattr(exc, "retryable", False)):
                raise
            fallback_from = decision.model
            alt_tier = "small" if decision.tier == "strong" else "strong"
            alt_model = self.settings.small_model if alt_tier == "small" else self.settings.strong_model
            alt_decision = replace(decision, tier=alt_tier, model=alt_model)
            iterator = self.provider.stream(alt_decision.model, messages, params, tier=alt_decision.tier)
            first_chunk = await anext(iterator, None)
            return alt_decision, iterator, first_chunk, fallback_from

    @staticmethod
    async def _stream_chunks(first_chunk, iterator) -> AsyncIterator[StreamChunk]:
        pending = first_chunk
        try:
            while True:
                if pending is not None:
                    chunk = pending
                    pending = None
                else:
                    try:
                        chunk = await anext(iterator)
                    except StopAsyncIteration:
                        break
                yield chunk
        finally:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()

    # ---- main entry point (non-streaming) ------------------------------
    async def complete(
        self,
        body: dict,
        cache_bypass: bool = False,
        router_threshold: float | None = None,
    ) -> tuple[dict, dict[str, str]]:
        start = time.perf_counter()
        requested_model, messages, params, params_key = self._parse_request(body, router_threshold)
        if body.get("stream") is True:
            raise RequestError("Use the streaming path when stream is true.")
        created_wall = time.time()
        completion_id = "chatcmpl-" + secrets.token_hex(12)

        is_auto = requested_model == self.settings.auto_model
        if not is_auto:
            completion = await self.provider.complete(requested_model, messages, params)
            cost_usd = self.estimate_cost(requested_model, completion.prompt_tokens, completion.completion_tokens)
            usage = self._usage(completion.prompt_tokens, completion.completion_tokens)
            router_meta = {
                "cache_hit": False,
                "cache_similarity": None,
                "cache_age_seconds": None,
                "route": "passthrough",
                "routed_model": requested_model,
                "router_backend": "none",
                "threshold": None,
                "hard_probability": None,
                "difficulty": None,
                "domain": None,
                "domain_confidence": None,
                "routing_ms": 0.0,
                "estimated_cost_usd": cost_usd,
                "always_frontier_cost_usd": cost_usd,
                "cost_saved_usd": 0.0,
                "provider": self.provider.name,
                "fallback_used": False,
                "fallback_from_model": None,
            }
            response = self._response(
                completion_id, int(created_wall), requested_model, completion.content,
                completion.finish_reason, usage, router_meta,
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            await self._log({
                "created_at": created_wall, "request_id": completion_id,
                "requested_model": requested_model, "routed_model": requested_model,
                "route": "passthrough", "cache_hit": 0, "difficulty": None,
                "hard_probability": None, "domain": None, "router_backend": "none",
                "routing_ms": 0.0, "latency_ms": latency_ms,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "cost_usd": cost_usd, "always_frontier_cost_usd": cost_usd,
                "cost_saved_usd": 0.0, "fallback_from": None,
            })
            return response, self._headers("passthrough", requested_model, False, 0.0, latency_ms)

        last_user_text = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"),
            messages[-1]["content"],
        )
        cache_text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        cache_allowed = bool(self.settings.cache_enabled and not cache_bypass and self.cache is not None)
        effective_threshold = self.router.threshold if router_threshold is None else float(router_threshold)
        namespace = self._cache_namespace(requested_model, threshold=effective_threshold)

        routing_start = time.perf_counter()
        embedding = lexical_embedding = guard = None
        if cache_allowed:
            embedding, lexical_embedding, guard, hit = await self._lookup_cache(
                namespace, params_key, messages, cache_text
            )
            if hit is not None:
                routing_ms = (time.perf_counter() - routing_start) * 1000.0
                payload = hit.payload
                router_meta, usage, prompt_tokens, completion_tokens, frontier_cost, saved = (
                    self._cache_hit_context(payload, hit, routing_ms)
                )
                response = self._response(
                    completion_id, int(created_wall), payload["model"], payload["content"],
                    payload["finish_reason"], usage, router_meta,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                await self._log({
                    "created_at": created_wall, "request_id": completion_id,
                    "requested_model": requested_model, "routed_model": payload["model"],
                    "route": "cache", "cache_hit": 1, "difficulty": payload["difficulty"],
                    "hard_probability": payload["hard_probability"], "domain": payload["domain"],
                    "router_backend": payload["router_backend"], "routing_ms": routing_ms,
                    "latency_ms": latency_ms, "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens, "cost_usd": 0.0,
                    "always_frontier_cost_usd": frontier_cost, "cost_saved_usd": saved,
                    "fallback_from": payload.get("fallback_from_model"),
                })
                return response, self._headers("cache", payload["model"], True, routing_ms, latency_ms)

        decision = await asyncio.to_thread(self.router.decide, last_user_text, router_threshold)
        routing_ms = (time.perf_counter() - routing_start) * 1000.0
        decision, completion, fallback_from = await self._complete_with_fallback(decision, messages, params)
        cost_usd = self.estimate_cost(decision.model, completion.prompt_tokens, completion.completion_tokens)
        frontier_cost = self.estimate_cost(self.settings.strong_model, completion.prompt_tokens, completion.completion_tokens)
        saved = max(0.0, frontier_cost - cost_usd)
        usage = self._usage(completion.prompt_tokens, completion.completion_tokens)
        route = "strong" if decision.tier == "strong" else "small"
        router_meta = {
            "cache_hit": False,
            "cache_similarity": None,
            "cache_age_seconds": None,
            "route": route,
            "routed_model": decision.model,
            "router_backend": decision.backend,
            "threshold": decision.threshold,
            "hard_probability": round(decision.hard_probability, 4),
            "difficulty": decision.difficulty,
            "domain": decision.domain,
            "domain_confidence": round(decision.domain_confidence, 4),
            "routing_ms": round(routing_ms, 3),
            "estimated_cost_usd": cost_usd,
            "always_frontier_cost_usd": frontier_cost,
            "cost_saved_usd": saved,
            "provider": self.provider.name,
            "fallback_used": fallback_from is not None,
            "fallback_from_model": fallback_from,
        }
        response = self._response(
            completion_id, int(created_wall), decision.model, completion.content,
            completion.finish_reason, usage, router_meta,
        )
        if cache_allowed:
            payload = {
                "content": completion.content,
                "model": decision.model,
                "finish_reason": completion.finish_reason,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "difficulty": decision.difficulty,
                "hard_probability": round(decision.hard_probability, 4),
                "domain": decision.domain,
                "domain_confidence": round(decision.domain_confidence, 4),
                "router_backend": decision.backend,
                "threshold": decision.threshold,
                "fallback_used": fallback_from is not None,
                "fallback_from_model": fallback_from,
            }
            await asyncio.to_thread(
                self.cache.put, namespace, params_key, embedding, payload,
                guard=guard, prompt=cache_text, lexical_embedding=lexical_embedding,
            )
        latency_ms = (time.perf_counter() - start) * 1000.0
        await self._log({
            "created_at": created_wall, "request_id": completion_id,
            "requested_model": requested_model, "routed_model": decision.model,
            "route": route, "cache_hit": 0, "difficulty": decision.difficulty,
            "hard_probability": round(decision.hard_probability, 4), "domain": decision.domain,
            "router_backend": decision.backend, "routing_ms": routing_ms,
            "latency_ms": latency_ms, "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens, "cost_usd": cost_usd,
            "always_frontier_cost_usd": frontier_cost, "cost_saved_usd": saved,
            "fallback_from": fallback_from,
        })
        return response, self._headers(
            route, decision.model, False, routing_ms, latency_ms,
            cache_allowed=cache_allowed, fallback_from=fallback_from,
        )

    # ---- streaming entry point ----------------------------------------
    async def stream_complete(
        self,
        body: dict,
        cache_bypass: bool = False,
        router_threshold: float | None = None,
    ) -> tuple[AsyncIterator[str], dict[str, str]]:
        start = time.perf_counter()
        requested_model, messages, params, params_key = self._parse_request(body, router_threshold)
        if body.get("stream") is not True:
            raise RequestError("stream must be true for a streaming request.")
        created_wall = time.time()
        completion_id = "chatcmpl-" + secrets.token_hex(12)
        is_auto = requested_model == self.settings.auto_model

        if not is_auto:
            iterator = self.provider.stream(requested_model, messages, params)
            first_chunk = await anext(iterator, None)
            headers = self._headers("passthrough", requested_model, False, 0.0)

            async def passthrough_events() -> AsyncIterator[str]:
                parts: list[str] = []
                finish_reason = None
                prompt_tokens = None
                completion_tokens = None
                yield self._sse(self._chunk_payload(
                    completion_id, int(created_wall), requested_model, {"role": "assistant", "content": ""}
                ))
                try:
                    async for chunk in self._stream_chunks(first_chunk, iterator):
                        if chunk.content:
                            parts.append(chunk.content)
                            yield self._sse(self._chunk_payload(
                                completion_id, int(created_wall), requested_model, {"content": chunk.content}
                            ))
                        if chunk.finish_reason:
                            finish_reason = chunk.finish_reason
                        if chunk.prompt_tokens is not None:
                            prompt_tokens = chunk.prompt_tokens
                        if chunk.completion_tokens is not None:
                            completion_tokens = chunk.completion_tokens
                except Exception as exc:
                    logger.exception("Upstream stream failed")
                    message = str(exc) if isinstance(exc, ProviderError) else f"Upstream stream failed: {type(exc).__name__}"
                    yield self._sse({"error": {"message": message, "type": "upstream_error", "param": None, "code": None}})
                    yield "data: [DONE]\n\n"
                    return
                content = "".join(parts)
                prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
                if prompt_tokens is None:
                    prompt_tokens = estimate_tokens(prompt_text) + 4
                if completion_tokens is None:
                    completion_tokens = estimate_tokens(content)
                finish_reason = finish_reason or "stop"
                cost_usd = self.estimate_cost(requested_model, prompt_tokens, completion_tokens)
                usage = self._usage(prompt_tokens, completion_tokens)
                router_meta = {
                    "cache_hit": False,
                    "cache_similarity": None,
                    "cache_age_seconds": None,
                    "route": "passthrough",
                    "routed_model": requested_model,
                    "router_backend": "none",
                    "threshold": None,
                    "hard_probability": None,
                    "difficulty": None,
                    "domain": None,
                    "domain_confidence": None,
                    "routing_ms": 0.0,
                    "estimated_cost_usd": cost_usd,
                    "always_frontier_cost_usd": cost_usd,
                    "cost_saved_usd": 0.0,
                    "provider": self.provider.name,
                    "fallback_used": False,
                    "fallback_from_model": None,
                }
                latency_ms = (time.perf_counter() - start) * 1000.0
                await self._log({
                    "created_at": created_wall, "request_id": completion_id,
                    "requested_model": requested_model, "routed_model": requested_model,
                    "route": "passthrough", "cache_hit": 0, "difficulty": None,
                    "hard_probability": None, "domain": None, "router_backend": "none",
                    "routing_ms": 0.0, "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                    "cost_usd": cost_usd, "always_frontier_cost_usd": cost_usd,
                    "cost_saved_usd": 0.0, "fallback_from": None,
                })
                yield self._sse(self._chunk_payload(
                    completion_id, int(created_wall), requested_model, {},
                    finish_reason=finish_reason, usage=usage, router=router_meta,
                ))
                yield "data: [DONE]\n\n"

            return passthrough_events(), headers

        last_user_text = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"),
            messages[-1]["content"],
        )
        cache_text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        cache_allowed = bool(self.settings.cache_enabled and not cache_bypass and self.cache is not None)
        effective_threshold = self.router.threshold if router_threshold is None else float(router_threshold)
        namespace = self._cache_namespace(requested_model, threshold=effective_threshold)

        routing_start = time.perf_counter()
        embedding = lexical_embedding = guard = None
        if cache_allowed:
            embedding, lexical_embedding, guard, hit = await self._lookup_cache(
                namespace, params_key, messages, cache_text
            )
            if hit is not None:
                routing_ms = (time.perf_counter() - routing_start) * 1000.0
                payload = hit.payload
                router_meta, usage, prompt_tokens, completion_tokens, frontier_cost, saved = (
                    self._cache_hit_context(payload, hit, routing_ms)
                )
                headers = self._headers("cache", payload["model"], True, routing_ms)
                cached_content = payload["content"]

                async def cache_hit_events() -> AsyncIterator[str]:
                    yield self._sse(self._chunk_payload(
                        completion_id, int(created_wall), payload["model"],
                        {"role": "assistant", "content": ""},
                    ))
                    pieces = _stream_pieces(cached_content)
                    for index in range(0, len(pieces), 3):
                        yield self._sse(self._chunk_payload(
                            completion_id, int(created_wall), payload["model"],
                            {"content": "".join(pieces[index:index + 3])},
                        ))
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    await self._log({
                        "created_at": created_wall, "request_id": completion_id,
                        "requested_model": requested_model, "routed_model": payload["model"],
                        "route": "cache", "cache_hit": 1, "difficulty": payload["difficulty"],
                        "hard_probability": payload["hard_probability"], "domain": payload["domain"],
                        "router_backend": payload["router_backend"], "routing_ms": routing_ms,
                        "latency_ms": latency_ms, "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens, "cost_usd": 0.0,
                        "always_frontier_cost_usd": frontier_cost, "cost_saved_usd": saved,
                        "fallback_from": payload.get("fallback_from_model"),
                    })
                    yield self._sse(self._chunk_payload(
                        completion_id, int(created_wall), payload["model"], {},
                        finish_reason=payload["finish_reason"], usage=usage, router=router_meta,
                    ))
                    yield "data: [DONE]\n\n"

                return cache_hit_events(), headers

        decision = await asyncio.to_thread(self.router.decide, last_user_text, router_threshold)
        routing_ms = (time.perf_counter() - routing_start) * 1000.0
        decision, iterator, first_chunk, fallback_from = await self._open_provider_stream(
            decision, messages, params
        )
        route = "strong" if decision.tier == "strong" else "small"
        headers = self._headers(
            route, decision.model, False, routing_ms,
            cache_allowed=cache_allowed, fallback_from=fallback_from,
        )

        async def auto_events() -> AsyncIterator[str]:
            parts: list[str] = []
            finish_reason = None
            prompt_tokens = None
            completion_tokens = None
            yield self._sse(self._chunk_payload(
                completion_id, int(created_wall), decision.model,
                {"role": "assistant", "content": ""},
            ))
            try:
                async for chunk in self._stream_chunks(first_chunk, iterator):
                    if chunk.content:
                        parts.append(chunk.content)
                        yield self._sse(self._chunk_payload(
                            completion_id, int(created_wall), decision.model,
                            {"content": chunk.content},
                        ))
                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason
                    if chunk.prompt_tokens is not None:
                        prompt_tokens = chunk.prompt_tokens
                    if chunk.completion_tokens is not None:
                        completion_tokens = chunk.completion_tokens
            except Exception as exc:
                logger.exception("Upstream stream failed")
                message = str(exc) if isinstance(exc, ProviderError) else f"Upstream stream failed: {type(exc).__name__}"
                yield self._sse({"error": {"message": message, "type": "upstream_error", "param": None, "code": None}})
                yield "data: [DONE]\n\n"
                return
            content = "".join(parts)
            prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            if prompt_tokens is None:
                prompt_tokens = estimate_tokens(prompt_text) + 4
            if completion_tokens is None:
                completion_tokens = estimate_tokens(content)
            finish_reason = finish_reason or "stop"
            cost_usd = self.estimate_cost(decision.model, prompt_tokens, completion_tokens)
            frontier_cost = self.estimate_cost(self.settings.strong_model, prompt_tokens, completion_tokens)
            saved = max(0.0, frontier_cost - cost_usd)
            usage = self._usage(prompt_tokens, completion_tokens)
            router_meta = {
                "cache_hit": False,
                "cache_similarity": None,
                "cache_age_seconds": None,
                "route": route,
                "routed_model": decision.model,
                "router_backend": decision.backend,
                "threshold": decision.threshold,
                "hard_probability": round(decision.hard_probability, 4),
                "difficulty": decision.difficulty,
                "domain": decision.domain,
                "domain_confidence": round(decision.domain_confidence, 4),
                "routing_ms": round(routing_ms, 3),
                "estimated_cost_usd": cost_usd,
                "always_frontier_cost_usd": frontier_cost,
                "cost_saved_usd": saved,
                "provider": self.provider.name,
                "fallback_used": fallback_from is not None,
                "fallback_from_model": fallback_from,
            }
            if cache_allowed:
                payload = {
                    "content": content,
                    "model": decision.model,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "difficulty": decision.difficulty,
                    "hard_probability": round(decision.hard_probability, 4),
                    "domain": decision.domain,
                    "domain_confidence": round(decision.domain_confidence, 4),
                    "router_backend": decision.backend,
                    "threshold": decision.threshold,
                    "fallback_used": fallback_from is not None,
                    "fallback_from_model": fallback_from,
                }
                await asyncio.to_thread(
                    self.cache.put, namespace, params_key, embedding, payload,
                    guard=guard, prompt=cache_text, lexical_embedding=lexical_embedding,
                )
            latency_ms = (time.perf_counter() - start) * 1000.0
            await self._log({
                "created_at": created_wall, "request_id": completion_id,
                "requested_model": requested_model, "routed_model": decision.model,
                "route": route, "cache_hit": 0, "difficulty": decision.difficulty,
                "hard_probability": round(decision.hard_probability, 4), "domain": decision.domain,
                "router_backend": decision.backend, "routing_ms": routing_ms,
                "latency_ms": latency_ms, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "cost_usd": cost_usd,
                "always_frontier_cost_usd": frontier_cost, "cost_saved_usd": saved,
                "fallback_from": fallback_from,
            })
            yield self._sse(self._chunk_payload(
                completion_id, int(created_wall), decision.model, {},
                finish_reason=finish_reason, usage=usage, router=router_meta,
            ))
            yield "data: [DONE]\n\n"

        return auto_events(), headers

    # ---- admin / dashboard -------------------------------------------
    def clear_cache(self) -> None:
        self.cache.clear()

    def stats(self) -> dict:
        summary = self.log.summary()
        provider_info = {
            "name": self.provider.name,
            "offline": bool(getattr(self.provider, "is_mock", False)),
            "small_model": self.settings.small_model,
            "strong_model": self.settings.strong_model,
        }
        if provider_info["offline"]:
            provider_info["simulated_latency_ms"] = {
                "small": self.settings.mock_small_latency_ms,
                "strong": self.settings.mock_strong_latency_ms,
            }
        return {
            **summary,
            "cache": self.cache.stats(),
            "cache_enabled": self.settings.cache_enabled,
            "cache_backend": (self.settings.cache_backend or "memory").strip().lower(),
            "cache_embedder": {"name": self.embedder.name, "dim": self.embedder.dim},
            "router": self.router.info(),
            "provider": provider_info,
            "pricing": self.prices,
            "models": {
                "auto": self.settings.auto_model,
                "small": self.settings.small_model,
                "strong": self.settings.strong_model,
            },
            "upstream_resilience": {
                "max_retries": max(0, int(self.settings.upstream_max_retries)),
                "retry_base_delay_seconds": self.settings.upstream_retry_base_delay,
                "retry_max_delay_seconds": self.settings.upstream_retry_max_delay,
                "tier_fallback_enabled": self.settings.tier_fallback_enabled,
            },
            "limits": {"max_request_bytes": self.settings.max_request_bytes},
        }

    async def aclose(self) -> None:
        await self.provider.aclose()
        self.log.close()


def should_bypass_cache(header_value: str | None) -> bool:
    return bool(header_value) and header_value.strip().lower() in CACHE_BYPASS_VALUES


def copy_cached(payload: dict) -> dict:
    """Exposed for tests: cached payloads must not be mutated by callers."""
    return copy.deepcopy(payload)
