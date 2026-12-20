"""Optional Redis-backed semantic cache for shared, multi-worker deployments."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import uuid
from typing import Any, Callable

from .cache import (
    CacheHit,
    SemanticCache,
    coerce_guard,
    dot_product,
    guard_compatible,
    normalize_vector,
)

try:  # Optional dependency; install requirements-redis.txt to use it.
    import redis as redis_lib
except ImportError:  # pragma: no cover - exercised only without the extra package
    redis_lib = None


class RedisCacheBackend:
    """SemanticCache-compatible backend stored in Redis.

    Keys under ``key_prefix``:
    - ``stats``: hash of hit/miss/store/eviction counters
    - ``lru``: sorted set of entry keys scored by last-use time for eviction
    - ``scopes``: set of active scope keys (bounded stats without SCAN)
    - ``scope:<hash>``: set of entry keys sharing namespace, params and guard scope
    - ``entry:<id>``: JSON entry with a Redis TTL

    Sorted sets and sets are deduplicated by Redis, so concurrent hits cannot
    create duplicate list entries. Lookups fetch a whole scope with one MGET.
    """

    def __init__(
        self,
        threshold: float = 0.86,
        ttl_seconds: float = 3600.0,
        max_entries: int = 512,
        dim: int = 512,
        url: str = "redis://localhost:6379/0",
        key_prefix: str = "llm_router:cache",
        clock: Callable[[], float] = time.time,
        strict_guard: bool = True,
        lexical_guard_threshold: float = 0.70,
        client: Any | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.threshold = float(threshold)
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = int(max_entries)
        self.dim = int(dim)
        self.strict_guard = bool(strict_guard)
        self.lexical_guard_threshold = float(lexical_guard_threshold)
        self._clock = clock
        self._lru_seq = 0
        self._prefix = key_prefix.rstrip(":")
        if client is None:
            if redis_lib is None:
                raise RuntimeError(
                    "CACHE_BACKEND=redis needs the 'redis' package. "
                    "Install requirements-redis.txt or use CACHE_BACKEND=memory."
                )
            client = redis_lib.Redis.from_url(url, decode_responses=True)
        self._client = client

    # -- keys -----------------------------------------------------------------
    @property
    def _stats_key(self) -> str:
        return f"{self._prefix}:stats"

    @property
    def _lru_key(self) -> str:
        return f"{self._prefix}:lru"

    @property
    def _scopes_key(self) -> str:
        return f"{self._prefix}:scopes"

    def _scope_key(self, namespace: str, params_key: str, guard: tuple[Any, ...]) -> str:
        scope = guard if self.strict_guard else tuple(guard[:3])
        raw = json.dumps([namespace, params_key, scope], separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()
        return f"{self._prefix}:scope:{digest}"

    def _entry_key(self) -> str:
        return f"{self._prefix}:entry:{uuid.uuid4().hex}"

    def _incr(self, field: str, amount: int = 1) -> None:
        self._client.hincrby(self._stats_key, field, amount)

    def _lru_score(self, now: float) -> float:
        # Break same-clock ties in insertion order so ZPOPMIN is deterministic.
        self._lru_seq += 1
        return float(now) + (self._lru_seq % 1_000_000) * 1e-9

    def _load_entry(self, key: str) -> dict | None:
        raw = self._client.get(key)
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            self._client.delete(key)
            return None
        return data

    def _load_entries(self, keys: list[str]) -> list[dict | None]:
        if not keys:
            return []
        raws = self._client.mget(*keys)
        if raws is None:
            raws = [None] * len(keys)
        entries: list[dict | None] = []
        for key, raw in zip(keys, raws):
            if raw is None:
                entries.append(None)
                continue
            try:
                entries.append(json.loads(raw))
            except (TypeError, ValueError):
                self._client.delete(key)
                entries.append(None)
        return entries

    def _prune_scope(self, scope_key: str) -> None:
        if int(self._client.scard(scope_key)) == 0:
            self._client.delete(scope_key)
            self._client.srem(self._scopes_key, scope_key)

    def _drop_entry(self, key: str, data: dict | None = None, scope_key: str | None = None) -> None:
        self._client.delete(key)
        self._client.zrem(self._lru_key, key)
        scope = scope_key or (data or {}).get("scope_key")
        if scope:
            self._client.srem(scope, key)
            self._prune_scope(scope)

    def _pop_lru_member(self) -> str | None:
        popped = self._client.zpopmin(self._lru_key, 1)
        if not popped:
            return None
        if isinstance(popped, dict):
            return next(iter(popped), None)
        first = popped[0]
        if isinstance(first, (list, tuple)):
            return first[0] if first else None
        return first

    # -- CacheBackend protocol ------------------------------------------------
    def lookup(
        self,
        namespace: str,
        params_key: str,
        embedding: list[float] | tuple[float, ...],
        guard: tuple[Any, ...] | None = None,
        lexical_embedding: list[float] | tuple[float, ...] | None = None,
    ) -> CacheHit | None:
        vector = normalize_vector(embedding, self.dim)
        guard = coerce_guard(guard)
        query_lexical = normalize_vector(lexical_embedding) if lexical_embedding is not None else vector
        scope_key = self._scope_key(namespace, params_key, guard)
        now = self._clock()
        best_key: str | None = None
        best_data: dict | None = None
        best_similarity = -math.inf
        members = sorted(self._client.smembers(scope_key) or ())
        entries = self._load_entries(members)
        for key, data in zip(members, entries):
            if data is None:
                self._drop_entry(key, None, scope_key)
                self._incr("expirations")
                continue
            if float(data.get("expires_at", 0.0)) <= now:
                self._drop_entry(key, data, scope_key)
                self._incr("expirations")
                continue
            if data.get("namespace") != namespace or data.get("params_key") != params_key:
                continue
            entry_guard = tuple(tuple(part) for part in data.get("guard", []))
            entry_lexical_raw = data.get("lexical_embedding") or data.get("embedding") or []
            entry_lexical = tuple(float(value) for value in entry_lexical_raw)
            if not guard_compatible(
                self.strict_guard,
                entry_guard,
                guard,
                entry_lexical,
                query_lexical,
                self.lexical_guard_threshold,
            ):
                continue
            entry_embedding = tuple(float(value) for value in data.get("embedding", []))
            if len(entry_embedding) != len(vector):
                continue
            similarity = dot_product(vector, entry_embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_key = key
                best_data = data
        self._prune_scope(scope_key)
        if best_key is not None and best_data is not None and best_similarity >= self.threshold:
            # ZADD updates the recency score and never creates a duplicate.
            self._client.zadd(self._lru_key, {best_key: self._lru_score(now)})
            self._incr("hits")
            return CacheHit(
                payload=copy.deepcopy(best_data["payload"]),
                similarity=float(best_similarity),
                age_seconds=float(now - float(best_data.get("created_at", now))),
            )
        self._incr("misses")
        return None

    def put(
        self,
        namespace: str,
        params_key: str,
        embedding: list[float] | tuple[float, ...],
        payload: dict,
        guard: tuple[Any, ...] | None = None,
        prompt: str = "",
        lexical_embedding: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        vector = normalize_vector(embedding, self.dim)
        guard = coerce_guard(guard)
        query_lexical = normalize_vector(lexical_embedding) if lexical_embedding is not None else vector
        scope_key = self._scope_key(namespace, params_key, guard)
        now = self._clock()

        # Replace a near-duplicate in the same scope instead of storing it twice.
        members = sorted(self._client.smembers(scope_key) or ())
        entries = self._load_entries(members)
        for key, data in zip(members, entries):
            if data is None:
                self._drop_entry(key, None, scope_key)
                self._incr("expirations")
                continue
            if float(data.get("expires_at", 0.0)) <= now:
                self._drop_entry(key, data, scope_key)
                self._incr("expirations")
                continue
            entry_guard = tuple(tuple(part) for part in data.get("guard", []))
            entry_lexical = tuple(float(value) for value in (data.get("lexical_embedding") or data.get("embedding") or []))
            if not guard_compatible(
                self.strict_guard,
                entry_guard,
                guard,
                entry_lexical,
                query_lexical,
                self.lexical_guard_threshold,
            ):
                continue
            entry_embedding = tuple(float(value) for value in data.get("embedding", []))
            if len(entry_embedding) == len(vector) and dot_product(vector, entry_embedding) >= self.threshold:
                self._drop_entry(key, data, scope_key)
                break
        self._prune_scope(scope_key)

        # Evict globally least-recently-used entries until there is room.
        while int(self._client.zcard(self._lru_key)) >= self.max_entries:
            old_key = self._pop_lru_member()
            if not old_key:
                break
            old_data = self._load_entry(old_key)
            if old_data is None:
                # The entry expired in Redis before its LRU turn; clean the
                # scope membership if the data is unavailable.
                self._client.delete(old_key)
                self._incr("expirations")
                continue
            self._drop_entry(old_key, old_data)
            self._incr("evictions")

        key = self._entry_key()
        data = {
            "namespace": namespace,
            "params_key": params_key,
            "guard": [list(part) for part in guard],
            "embedding": list(vector),
            "lexical_embedding": list(query_lexical),
            "payload": copy.deepcopy(payload),
            "created_at": now,
            "expires_at": now + self.ttl_seconds,
            "prompt": prompt,
            "scope_key": scope_key,
        }
        redis_ttl = max(1, int(math.ceil(self.ttl_seconds)))
        self._client.setex(key, redis_ttl, json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        self._client.sadd(scope_key, key)
        self._client.sadd(self._scopes_key, scope_key)
        self._client.zadd(self._lru_key, {key: self._lru_score(now)})
        self._incr("stores")

    def clear(self) -> None:
        keys = list(self._client.scan_iter(match=f"{self._prefix}:*"))
        if keys:
            self._client.delete(*keys)

    def stats(self) -> dict:
        raw = self._client.hgetall(self._stats_key) or {}
        counters = {str(key): int(value) for key, value in raw.items()}
        hits = counters.get("hits", 0)
        misses = counters.get("misses", 0)
        total = hits + misses
        return {
            "backend": "redis",
            "entries": int(self._client.zcard(self._lru_key)),
            "buckets": int(self._client.scard(self._scopes_key)),
            "capacity": self.max_entries,
            "threshold": self.threshold,
            "ttl_seconds": self.ttl_seconds,
            "dim": self.dim,
            "strict_guard": self.strict_guard,
            "lexical_guard_threshold": self.lexical_guard_threshold,
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / total, 4) if total else 0.0,
            "evictions": counters.get("evictions", 0),
            "expirations": counters.get("expirations", 0),
            "stores": counters.get("stores", 0),
        }


def make_cache_backend(
    settings,
    dim: int,
    strict_guard: bool = True,
    clock: Callable[[], float] | None = None,
    client: Any | None = None,
):
    """Build the configured cache backend. Memory stays the default."""
    backend = (settings.cache_backend or "memory").strip().lower()
    if backend == "memory":
        kwargs = {}
        if clock is not None:
            kwargs["clock"] = clock
        return SemanticCache(
            threshold=settings.cache_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            max_entries=settings.cache_max_entries,
            dim=dim,
            strict_guard=strict_guard,
            **kwargs,
        )
    if backend == "redis":
        kwargs = {}
        if clock is not None:
            kwargs["clock"] = clock
        return RedisCacheBackend(
            threshold=settings.cache_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            max_entries=settings.cache_max_entries,
            dim=dim,
            url=settings.redis_url,
            key_prefix=settings.redis_key_prefix,
            strict_guard=strict_guard,
            client=client,
            **kwargs,
        )
    raise ValueError(f"Unknown CACHE_BACKEND {settings.cache_backend!r}; use 'memory' or 'redis'.")
