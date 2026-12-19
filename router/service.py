"""Request pipeline: validate, cache lookup, route, call provider, cost, log."""

from __future__ import annotations

import copy
import json
import secrets
import time
from pathlib import Path

from .cache import SemanticCache
from .classifier import Router
from .config import Settings
from .features import cache_guard, hash_embed
from .providers import make_provider
from .storage import RequestLog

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


class RouterService:
    def __init__(
        self,
        settings: Settings,
        provider=None,
        log: RequestLog | None = None,
        cache: SemanticCache | None = None,
        router: Router | None = None,
        prices: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider if provider is not None else make_provider(settings)
        self.log = log if log is not None else RequestLog(settings.db_path)
        self.cache = cache if cache is not None else SemanticCache(
            threshold=settings.cache_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            max_entries=settings.cache_max_entries,
            dim=settings.cache_embedding_dim,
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
    def _headers(route: str, model: str, cache_hit: bool, routing_ms: float, latency_ms: float | None = None) -> dict[str, str]:
        headers = {
            "x-router-cache": "HIT" if cache_hit else ("MISS" if route != "passthrough" else "BYPASS"),
            "x-router-route": route,
            "x-router-model": model,
            "x-router-routing-ms": f"{routing_ms:.3f}",
        }
        if latency_ms is not None:
            headers["x-router-latency-ms"] = f"{latency_ms:.3f}"
        return headers

    def _log(self, record: dict) -> None:
        self.log.record(record)

    # ---- main entry point --------------------------------------------
    async def complete(self, body: dict, cache_bypass: bool = False) -> tuple[dict, dict[str, str]]:
        start = time.perf_counter()
        created_wall = time.time()
        if not isinstance(body, dict):
            raise RequestError("Request body must be a JSON object")
        if body.get("stream"):
            raise RequestError("Streaming is not supported. Set stream to false.")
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
            }
            response = self._response(
                completion_id, int(created_wall), requested_model, completion.content,
                completion.finish_reason, usage, router_meta,
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            self._log({
                "created_at": created_wall, "request_id": completion_id,
                "requested_model": requested_model, "routed_model": requested_model,
                "route": "passthrough", "cache_hit": 0, "difficulty": None,
                "hard_probability": None, "domain": None, "router_backend": "none",
                "routing_ms": 0.0, "latency_ms": latency_ms,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "cost_usd": cost_usd, "always_frontier_cost_usd": cost_usd,
                "cost_saved_usd": 0.0,
            })
            return response, self._headers("passthrough", requested_model, False, 0.0, latency_ms)

        last_user_text = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"),
            messages[-1]["content"],
        )
        cache_text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        cache_allowed = bool(self.settings.cache_enabled and not cache_bypass and self.cache is not None)

        routing_start = time.perf_counter()
        embedding: list[float] | None = None
        guard = None
        if cache_allowed:
            embedding = hash_embed(cache_text, dim=self.settings.cache_embedding_dim)
            # Anchors come from the user prompt, not from role prefixes such as "user:".
            guard = cache_guard(last_user_text)
            hit = self.cache.lookup(requested_model, params_key, embedding, guard)
            if hit is not None:
                routing_ms = (time.perf_counter() - routing_start) * 1000.0
                payload = hit.payload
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
                }
                response = self._response(
                    completion_id, int(created_wall), payload["model"], payload["content"],
                    payload["finish_reason"], usage, router_meta,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                self._log({
                    "created_at": created_wall, "request_id": completion_id,
                    "requested_model": requested_model, "routed_model": payload["model"],
                    "route": "cache", "cache_hit": 1, "difficulty": payload["difficulty"],
                    "hard_probability": payload["hard_probability"], "domain": payload["domain"],
                    "router_backend": payload["router_backend"], "routing_ms": routing_ms,
                    "latency_ms": latency_ms, "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens, "cost_usd": 0.0,
                    "always_frontier_cost_usd": frontier_cost, "cost_saved_usd": saved,
                })
                return response, self._headers("cache", payload["model"], True, routing_ms, latency_ms)

        decision = self.router.decide(last_user_text)
        routing_ms = (time.perf_counter() - routing_start) * 1000.0
        completion = await self.provider.complete(decision.model, messages, params)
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
            }
            self.cache.put(requested_model, params_key, embedding, payload, guard=guard, prompt=cache_text)
        latency_ms = (time.perf_counter() - start) * 1000.0
        self._log({
            "created_at": created_wall, "request_id": completion_id,
            "requested_model": requested_model, "routed_model": decision.model,
            "route": route, "cache_hit": 0, "difficulty": decision.difficulty,
            "hard_probability": round(decision.hard_probability, 4), "domain": decision.domain,
            "router_backend": decision.backend, "routing_ms": routing_ms,
            "latency_ms": latency_ms, "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens, "cost_usd": cost_usd,
            "always_frontier_cost_usd": frontier_cost, "cost_saved_usd": saved,
        })
        return response, self._headers(route, decision.model, False, routing_ms, latency_ms)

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
            "router": self.router.info(),
            "provider": provider_info,
            "pricing": self.prices,
            "models": {
                "auto": self.settings.auto_model,
                "small": self.settings.small_model,
                "strong": self.settings.strong_model,
            },
        }

    async def aclose(self) -> None:
        await self.provider.aclose()
        self.log.close()


def should_bypass_cache(header_value: str | None) -> bool:
    return bool(header_value) and header_value.strip().lower() in CACHE_BYPASS_VALUES


def copy_cached(payload: dict) -> dict:
    """Exposed for tests: cached payloads must not be mutated by callers."""
    return copy.deepcopy(payload)
