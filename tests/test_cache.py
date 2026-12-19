"""Unit tests for the semantic cache: similarity, guards, TTL and LRU eviction."""

from __future__ import annotations

import pytest

from router.cache import SemanticCache
from router.features import cache_guard, hash_embed


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def embed(text: str) -> list[float]:
    return hash_embed(text, dim=64)


def test_exact_and_paraphrase_hit() -> None:
    clock = FakeClock()
    cache = SemanticCache(threshold=0.86, ttl_seconds=60, max_entries=10, dim=64, clock=clock)
    original = "What is the capital of France?"
    paraphrase = "What's the capital city of France?"
    cache.put("auto", "{}", embed(original), {"answer": "Paris"}, guard=cache_guard(original))
    clock.advance(2.0)

    hit = cache.lookup("auto", "{}", embed(paraphrase), guard=cache_guard(paraphrase))

    assert hit is not None
    assert hit.payload == {"answer": "Paris"}
    assert hit.similarity >= 0.86
    assert hit.age_seconds == pytest.approx(2.0)
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 0
    assert stats["stores"] == 1


def test_guard_blocks_entity_swap_even_above_threshold() -> None:
    cache = SemanticCache(threshold=0.70, ttl_seconds=60, max_entries=10, dim=64)
    france = "What is the capital of France?"
    germany = "What is the capital of Germany?"
    # The lexical similarity is high, so only the guard prevents a wrong hit.
    from router.features import cosine_similarity

    assert cosine_similarity(embed(france), embed(germany)) >= 0.70
    cache.put("auto", "{}", embed(france), {"answer": "Paris"}, guard=cache_guard(france))

    assert cache.lookup("auto", "{}", embed(germany), guard=cache_guard(germany)) is None
    assert cache.stats()["misses"] == 1


def test_guard_blocks_negation_and_number_changes() -> None:
    cache = SemanticCache(threshold=0.50, ttl_seconds=60, max_entries=10, dim=64)
    positive = "Explain recursion with an example."
    negative = "Explain recursion without an example."
    cache.put("auto", "{}", embed(positive), {"answer": "positive"}, guard=cache_guard(positive))

    assert cache.lookup("auto", "{}", embed(negative), guard=cache_guard(negative)) is None

    first = "Solve x^2 - 5x + 6 = 0."
    second = "Solve x^2 - 7x + 12 = 0."
    assert cache_guard(first) != cache_guard(second)
    cache.put("auto", "{}", embed(first), {"answer": "x=2,3"}, guard=cache_guard(first))
    assert cache.lookup("auto", "{}", embed(second), guard=cache_guard(second)) is None


def test_below_threshold_is_a_miss() -> None:
    cache = SemanticCache(threshold=0.95, ttl_seconds=60, max_entries=10, dim=64)
    original = "What is the capital of France?"
    paraphrase = "What's the capital city of France?"
    cache.put("auto", "{}", embed(original), {"answer": "Paris"}, guard=cache_guard(original))

    assert cache.lookup("auto", "{}", embed(paraphrase), guard=cache_guard(paraphrase)) is None
    assert cache.stats()["misses"] == 1
    assert cache.stats()["hits"] == 0


def test_ttl_expiry() -> None:
    clock = FakeClock(100.0)
    cache = SemanticCache(threshold=0.80, ttl_seconds=10.0, max_entries=10, dim=64, clock=clock)
    text = "What is the capital of France?"
    cache.put("auto", "{}", embed(text), {"answer": "Paris"}, guard=cache_guard(text))

    clock.advance(9.9)
    assert cache.lookup("auto", "{}", embed(text), guard=cache_guard(text)) is not None

    clock.advance(0.2)
    assert cache.lookup("auto", "{}", embed(text), guard=cache_guard(text)) is None
    stats = cache.stats()
    assert stats["entries"] == 0
    assert stats["expirations"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_lru_eviction() -> None:
    cache = SemanticCache(threshold=0.999, ttl_seconds=60, max_entries=2, dim=64)
    texts = ["alpha topic one", "beta topic two", "gamma topic three"]
    for index, text in enumerate(texts[:2]):
        cache.put("auto", "{}", embed(text), {"answer": index})
    # Touch the first entry so the second becomes least recently used.
    assert cache.lookup("auto", "{}", embed(texts[0])) is not None
    cache.put("auto", "{}", embed(texts[2]), {"answer": 2})

    assert cache.lookup("auto", "{}", embed(texts[1])) is None
    assert cache.lookup("auto", "{}", embed(texts[0])).payload == {"answer": 0}
    assert cache.lookup("auto", "{}", embed(texts[2])).payload == {"answer": 2}
    stats = cache.stats()
    assert stats["entries"] == 2
    assert stats["evictions"] == 1


def test_namespace_and_params_isolated() -> None:
    cache = SemanticCache(threshold=0.80, ttl_seconds=60, max_entries=10, dim=64)
    text = "What is the capital of France?"
    cache.put("auto", '{"temperature":0}', embed(text), {"answer": "Paris"}, guard=cache_guard(text))

    assert cache.lookup("gpt-4o", '{"temperature":0}', embed(text), guard=cache_guard(text)) is None
    assert cache.lookup("auto", '{"temperature":0.7}', embed(text), guard=cache_guard(text)) is None
    assert cache.lookup("auto", '{"temperature":0}', embed(text), guard=cache_guard(text)) is not None


def test_near_duplicate_replaces_existing_entry() -> None:
    cache = SemanticCache(threshold=0.86, ttl_seconds=60, max_entries=10, dim=64)
    original = "What is the capital of France?"
    paraphrase = "What's the capital city of France?"
    cache.put("auto", "{}", embed(original), {"answer": "old"}, guard=cache_guard(original))
    cache.put("auto", "{}", embed(paraphrase), {"answer": "new"}, guard=cache_guard(paraphrase))

    assert cache.stats()["entries"] == 1
    hit = cache.lookup("auto", "{}", embed(original), guard=cache_guard(original))
    assert hit is not None
    assert hit.payload == {"answer": "new"}
    assert hit.similarity >= 0.86

    exact = cache.lookup("auto", "{}", embed(paraphrase), guard=cache_guard(paraphrase))
    assert exact is not None
    assert exact.payload == {"answer": "new"}
    assert exact.similarity == pytest.approx(1.0, abs=1e-5)


def test_payload_is_copied_and_dimension_is_checked() -> None:
    cache = SemanticCache(threshold=0.8, ttl_seconds=60, max_entries=10, dim=64)
    payload = {"nested": {"answer": "Paris"}}
    cache.put("auto", "{}", embed("France capital"), payload)
    payload["nested"]["answer"] = "mutated after put"
    hit = cache.lookup("auto", "{}", embed("France capital"))
    assert hit.payload["nested"]["answer"] == "Paris"
    hit.payload["nested"]["answer"] = "mutated after hit"
    assert cache.lookup("auto", "{}", embed("France capital")).payload["nested"]["answer"] == "Paris"

    with pytest.raises(ValueError):
        cache.lookup("auto", "{}", [0.1, 0.2])
    with pytest.raises(ValueError):
        SemanticCache(threshold=1.5)
    with pytest.raises(ValueError):
        SemanticCache(max_entries=0)


def test_clear_and_stats() -> None:
    cache = SemanticCache(threshold=0.8, ttl_seconds=60, max_entries=5, dim=64)
    cache.put("auto", "{}", embed("one topic"), {"answer": 1})
    cache.lookup("auto", "{}", embed("another topic"))
    cache.clear()
    stats = cache.stats()
    assert stats["entries"] == 0
    assert stats["hits"] == 0
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.0
