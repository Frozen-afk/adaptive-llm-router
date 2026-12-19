"""In-memory semantic cache with TTL, guard checks and LRU eviction."""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

from .features import cache_guard, cosine_similarity


@dataclass
class CacheEntry:
    namespace: str
    params_key: str
    embedding: tuple[float, ...]
    guard: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
    payload: dict
    created_at: float
    expires_at: float
    prompt: str = ""


@dataclass
class CacheHit:
    payload: dict
    similarity: float
    age_seconds: float


class SemanticCache:
    """Bounded cache that matches on cosine similarity, not exact text.

    - Entries expire after ``ttl_seconds`` (checked lazily on lookup/put).
    - The least recently used entry is evicted when ``max_entries`` is reached.
    - Requests only match entries with the same namespace, generation params and
      guard anchors (proper nouns, numbers, negations).
    """

    def __init__(
        self,
        threshold: float = 0.86,
        ttl_seconds: float = 3600.0,
        max_entries: int = 512,
        dim: int = 512,
        clock: Callable[[], float] = time.monotonic,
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
        self._clock = clock
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._next_key = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0
        self._stores = 0

    def _purge_expired(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
        for key in expired:
            del self._entries[key]
            self._expirations += 1

    def _check_embedding(self, embedding: list[float] | tuple[float, ...]) -> tuple[float, ...]:
        if len(embedding) != self.dim:
            raise ValueError(f"embedding has dimension {len(embedding)}, expected {self.dim}")
        return tuple(float(value) for value in embedding)

    def lookup(
        self,
        namespace: str,
        params_key: str,
        embedding: list[float] | tuple[float, ...],
        guard: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None = None,
    ) -> CacheHit | None:
        vector = self._check_embedding(embedding)
        guard = guard if guard is not None else ((), (), ())
        with self._lock:
            now = self._clock()
            self._purge_expired(now)
            best_key: int | None = None
            best_similarity = -math.inf
            for key, entry in self._entries.items():
                if entry.namespace != namespace or entry.params_key != params_key:
                    continue
                if entry.guard != guard:
                    continue
                similarity = cosine_similarity(vector, entry.embedding)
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
        guard: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None = None,
        prompt: str = "",
    ) -> None:
        vector = self._check_embedding(embedding)
        guard = guard if guard is not None else ((), (), ())
        with self._lock:
            now = self._clock()
            self._purge_expired(now)

            # Replace a near-duplicate in the same scope instead of storing it twice.
            replace_key: int | None = None
            for key, entry in self._entries.items():
                if entry.namespace != namespace or entry.params_key != params_key:
                    continue
                if entry.guard != guard:
                    continue
                if cosine_similarity(vector, entry.embedding) >= self.threshold:
                    replace_key = key
                    break
            if replace_key is not None:
                del self._entries[replace_key]

            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

            key = self._next_key
            self._next_key += 1
            self._entries[key] = CacheEntry(
                namespace=namespace,
                params_key=params_key,
                embedding=vector,
                guard=guard,
                payload=copy.deepcopy(payload),
                created_at=now,
                expires_at=now + self.ttl_seconds,
                prompt=prompt,
            )
            self._stores += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict:
        with self._lock:
            now = self._clock()
            self._purge_expired(now)
            total = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "capacity": self.max_entries,
                "threshold": self.threshold,
                "ttl_seconds": self.ttl_seconds,
                "dim": self.dim,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "stores": self._stores,
            }


def embed_cache_text(text: str, dim: int = 512) -> tuple[list[float], tuple]:
    """Embed text and compute its safety guard in one place."""
    from .features import hash_embed

    return hash_embed(text, dim=dim), cache_guard(text)
