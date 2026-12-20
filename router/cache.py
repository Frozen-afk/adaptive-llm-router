"""In-memory semantic cache with TTL, guard checks and LRU eviction."""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .features import CacheGuard, cache_guard

_EMPTY_GUARD: CacheGuard = ((), (), (), ())


@dataclass
class CacheEntry:
    namespace: str
    params_key: str
    embedding: tuple[float, ...]
    lexical_embedding: tuple[float, ...] | None
    guard: tuple[Any, ...]
    payload: dict
    created_at: float
    expires_at: float
    prompt: str = ""


@dataclass
class CacheHit:
    payload: dict
    similarity: float
    age_seconds: float


def coerce_guard(guard: tuple[Any, ...] | None) -> tuple[Any, ...]:
    if guard is None:
        return _EMPTY_GUARD
    if len(guard) == 3:
        return tuple(guard) + ((),)
    return tuple(guard)


def normalize_vector(values: list[float] | tuple[float, ...], expected_dim: int | None = None) -> tuple[float, ...]:
    if expected_dim is not None and len(values) != expected_dim:
        raise ValueError(f"embedding has dimension {len(values)}, expected {expected_dim}")
    vector = tuple(float(value) for value in values)
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return tuple(value / norm for value in vector)


def dot_product(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right))))


def guard_compatible(
    strict_guard: bool,
    entry_guard_raw: tuple[Any, ...],
    guard_raw: tuple[Any, ...],
    entry_lexical: tuple[float, ...] | None,
    query_lexical: tuple[float, ...],
    lexical_guard_threshold: float,
) -> bool:
    """Shared guard rule for in-memory and Redis backends.

    Guards are case-folded, so "France" and "france" share one guard. Strict
    mode requires identical numbers, negations and content tokens. Semantic
    mode always checks numbers and negations, always blocks a one-for-one
    content-token swap (for example france/germany or compare/explain) even
    when the lexical cosine is low, and blocks small content changes when the
    lexical hash is also close (for example a template prompt that swaps one
    object and one modifier). Other wording changes rely on the neural vector.
    """
    entry_guard = coerce_guard(entry_guard_raw)
    guard = coerce_guard(guard_raw)
    if strict_guard:
        return entry_guard == guard
    if entry_guard[1:3] != guard[1:3]:
        return False
    entry_content = set(entry_guard[3])
    query_content = set(guard[3])
    if entry_content != query_content:
        entry_only = entry_content - query_content
        query_only = query_content - entry_content
        if len(entry_only) == 1 and len(query_only) == 1:
            return False
        # A near-subset with only one or two added task words is still a
        # different request (for example "reverse a list" vs "reverse a list
        # in Python" when the other prompt asks to write a function).
        if (not entry_only or not query_only) and max(len(entry_only), len(query_only)) <= 2:
            return False
        if len(entry_only) <= 2 and len(query_only) <= 2:
            if entry_lexical is not None and len(entry_lexical) == len(query_lexical):
                if dot_product(entry_lexical, query_lexical) >= 0.55:
                    return False
    return True


class CacheBackend(Protocol):
    """Storage interface shared by the in-memory cache and optional backends."""

    def lookup(
        self,
        namespace: str,
        params_key: str,
        embedding: list[float] | tuple[float, ...],
        guard: tuple[Any, ...] | None = None,
        lexical_embedding: list[float] | tuple[float, ...] | None = None,
    ) -> CacheHit | None: ...

    def put(
        self,
        namespace: str,
        params_key: str,
        embedding: list[float] | tuple[float, ...],
        payload: dict,
        guard: tuple[Any, ...] | None = None,
        prompt: str = "",
        lexical_embedding: list[float] | tuple[float, ...] | None = None,
    ) -> None: ...

    def clear(self) -> None: ...

    def stats(self) -> dict: ...


class SemanticCache:
    """Bounded in-memory cache that matches on cosine similarity, not exact text.

    - Entries expire after ``ttl_seconds`` (checked lazily on lookup/put).
    - The least recently used entry is evicted when ``max_entries`` is reached.
    - Requests only match entries with the same namespace, generation params and
      guard anchors (proper nouns, numbers, negations, content tokens).
    - Embeddings are stored as unit vectors, so matching is a plain dot product.
    - Entries are indexed into buckets by (namespace, params_key, guard), so a
      lookup scans only one scope instead of every cached entry.
    """

    def __init__(
        self,
        threshold: float = 0.86,
        ttl_seconds: float = 3600.0,
        max_entries: int = 512,
        dim: int = 512,
        clock: Callable[[], float] = time.monotonic,
        strict_guard: bool = True,
        lexical_guard_threshold: float = 0.70,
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
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._buckets: dict[tuple[Any, ...], set[int]] = {}
        self._next_key = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0
        self._stores = 0

    def _bucket_key(self, namespace: str, params_key: str, guard: tuple[Any, ...]) -> tuple[Any, ...]:
        # Strict mode uses the full guard. Semantic mode buckets by the anchor
        # scope; its content-token check depends on lexical similarity too.
        scope = guard if self.strict_guard else tuple(guard[:3])
        return (namespace, params_key, scope)

    def _remove_entry(self, key: int) -> CacheEntry:
        entry = self._entries.pop(key)
        bucket_key = self._bucket_key(entry.namespace, entry.params_key, entry.guard)
        bucket = self._buckets.get(bucket_key)
        if bucket is not None:
            bucket.discard(key)
            if not bucket:
                del self._buckets[bucket_key]
        return entry

    def _purge_expired(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
        for key in expired:
            self._remove_entry(key)
            self._expirations += 1

    def _unit_vector(self, embedding: list[float] | tuple[float, ...]) -> tuple[float, ...]:
        return normalize_vector(embedding, self.dim)

    def _guard_ok(
        self,
        entry: CacheEntry,
        guard: tuple[Any, ...],
        query_lexical: tuple[float, ...],
    ) -> bool:
        # A lexically close prompt is where a one-word swap is dangerous
        # (france/germany, string/list); guard_compatible requires matching
        # content tokens in that case. See the helper for both modes.
        return guard_compatible(
            self.strict_guard,
            entry.guard,
            guard,
            entry.lexical_embedding if entry.lexical_embedding is not None else entry.embedding,
            query_lexical,
            self.lexical_guard_threshold,
        )

    def lookup(
        self,
        namespace: str,
        params_key: str,
        embedding: list[float] | tuple[float, ...],
        guard: tuple[Any, ...] | None = None,
        lexical_embedding: list[float] | tuple[float, ...] | None = None,
    ) -> CacheHit | None:
        vector = self._unit_vector(embedding)
        guard = coerce_guard(guard)
        query_lexical = normalize_vector(lexical_embedding) if lexical_embedding is not None else vector
        bucket_key = self._bucket_key(namespace, params_key, guard)
        with self._lock:
            now = self._clock()
            self._purge_expired(now)
            best_key: int | None = None
            best_similarity = -math.inf
            for key in self._buckets.get(bucket_key, ()):
                entry = self._entries.get(key)
                if entry is None:
                    continue
                if not self._guard_ok(entry, guard, query_lexical):
                    continue
                similarity = dot_product(vector, entry.embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_key = key
            if best_key is not None and best_similarity >= self.threshold:
                entry = self._entries[best_key]
                self._entries.move_to_end(best_key)
                self._hits += 1
                return CacheHit(
                    payload=copy.deepcopy(entry.payload),
                    similarity=float(best_similarity),
                    age_seconds=float(now - entry.created_at),
                )
            self._misses += 1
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
        vector = self._unit_vector(embedding)
        guard = coerce_guard(guard)
        query_lexical = normalize_vector(lexical_embedding) if lexical_embedding is not None else vector
        bucket_key = self._bucket_key(namespace, params_key, guard)
        with self._lock:
            now = self._clock()
            self._purge_expired(now)

            # Replace a near-duplicate in the same scope instead of storing it twice.
            replace_key: int | None = None
            for key in self._buckets.get(bucket_key, ()):
                entry = self._entries.get(key)
                if entry is None:
                    continue
                if not self._guard_ok(entry, guard, query_lexical):
                    continue
                if dot_product(vector, entry.embedding) >= self.threshold:
                    replace_key = key
                    break
            if replace_key is not None:
                self._remove_entry(replace_key)

            while len(self._entries) >= self.max_entries:
                oldest_key = next(iter(self._entries))
                self._remove_entry(oldest_key)
                self._evictions += 1

            key = self._next_key
            self._next_key += 1
            self._entries[key] = CacheEntry(
                namespace=namespace,
                params_key=params_key,
                embedding=vector,
                lexical_embedding=query_lexical,
                guard=guard,
                payload=copy.deepcopy(payload),
                created_at=now,
                expires_at=now + self.ttl_seconds,
                prompt=prompt,
            )
            self._buckets.setdefault(bucket_key, set()).add(key)
            self._stores += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._buckets.clear()

    def stats(self) -> dict:
        with self._lock:
            now = self._clock()
            self._purge_expired(now)
            total = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "buckets": len(self._buckets),
                "capacity": self.max_entries,
                "threshold": self.threshold,
                "ttl_seconds": self.ttl_seconds,
                "dim": self.dim,
                "strict_guard": self.strict_guard,
                "lexical_guard_threshold": self.lexical_guard_threshold,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "stores": self._stores,
            }


def embed_cache_text(text: str, dim: int = 512) -> tuple[list[float], CacheGuard]:
    """Embed text and compute its safety guard in one place."""
    from .features import hash_embed

    return hash_embed(text, dim=dim), cache_guard(text)
