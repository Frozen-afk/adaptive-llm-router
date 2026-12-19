"""Unit tests for domain tags, the length heuristic and router backends."""

from __future__ import annotations

import json

import pytest

from router.classifier import (
    LinearHardnessBackend,
    Router,
    TransformerHardnessBackend,
    length_heuristic_is_hard,
)
from router.config import ROOT, Settings
from router.domains import classify_domain
from tests.conftest import write_baseline


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Write a Python function to reverse a list.", "coding"),
        ("Solve the integral of x^2 dx.", "math"),
        ("Write a haiku about autumn.", "writing"),
        ("Compare token bucket and sliding window rate limiters. Explain the trade-offs.", "reasoning"),
        ("What is the capital of France?", "factual"),
        ("Hello there.", "general"),
    ],
)
def test_domain_tags(text: str, expected: str) -> None:
    domain, confidence, scores = classify_domain(text)
    assert domain == expected
    assert 0.0 <= confidence <= 1.0
    if expected == "general":
        assert max(scores.values()) == 0
    else:
        assert scores[domain] == max(scores.values())


def test_length_heuristic_rule() -> None:
    assert length_heuristic_is_hard("one two three four", 4) is False
    assert length_heuristic_is_hard("one two three four five", 4) is True


def test_linear_backend_loads_and_scores_length(tmp_path) -> None:
    path = write_baseline(tmp_path / "baseline.json")
    backend = LinearHardnessBackend.from_path(path)

    short = backend.predict_proba("What is the capital of France?")
    long = backend.predict_proba(
        "Design a rate limiter for a public API that allows 100 requests per minute per user"
    )

    assert backend.name == "baseline"
    assert 0.0 <= short < 0.5 < long <= 1.0
    assert backend.info["hash_dim"] == 2048


def test_router_chooses_model_by_threshold(tmp_path, settings) -> None:
    router = Router(settings)
    simple = router.decide("What is the capital of France?")
    hard = router.decide(
        "Design a rate limiter for a public API that allows 100 requests per minute per user"
    )

    assert simple.backend == "baseline"
    assert simple.difficulty == "simple"
    assert simple.tier == "small"
    assert simple.model == "mock-small"
    assert simple.domain == "factual"
    assert simple.hard_probability < 0.5

    assert hard.difficulty == "hard"
    assert hard.tier == "strong"
    assert hard.model == "mock-strong"
    assert hard.domain == "reasoning"
    assert hard.hard_probability >= 0.5

    always_hard = router.decide("What is the capital of France?", threshold=0.0)
    assert always_hard.model == "mock-strong"
    always_simple = router.decide(
        "Design a rate limiter for a public API that allows 100 requests per minute per user",
        threshold=1.0,
    )
    assert always_simple.model == "mock-small"


def test_auto_backend_falls_back_to_baseline_without_artifact(tmp_path, settings) -> None:
    auto_settings = Settings(
        router_backend="auto",
        router_model_dir=tmp_path / "does_not_exist",
        router_baseline_path=settings.router_baseline_path,
    )
    router = Router(auto_settings)
    assert router.backend.name == "baseline"
    assert router.info()["backend"] == "baseline"


def test_linear_backend_rejects_bad_artifact(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"type": "hashed_embedding_logreg", "hash_dim": 8, "weights": [1.0], "bias": 0.0}))
    with pytest.raises(ValueError):
        LinearHardnessBackend.from_path(path)

    with pytest.raises(ValueError):
        Router(Settings(router_backend="nope"))


def test_shipped_baseline_artifact_if_present() -> None:
    path = ROOT / "models" / "router_baseline.json"
    if not path.exists():
        pytest.skip("baseline artifact has not been trained yet")
    backend = LinearHardnessBackend.from_path(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    assert artifact["type"] == "hashed_embedding_logreg"
    assert len(artifact["weights"]) == artifact["hash_dim"] + artifact["length_features"]
    assert artifact["metrics"]["test"]["accuracy"] > 0.5
    probability = backend.predict_proba("What is the capital of France?")
    assert 0.0 <= probability <= 1.0


def test_finetuned_transformer_backend_if_present() -> None:
    model_dir = ROOT / "artifacts" / "router_deberta"
    if not (model_dir / "config.json").exists():
        pytest.skip("fine-tuned encoder has not been trained yet")
    backend = TransformerHardnessBackend(model_dir, max_length=192)
    easy = backend.predict_proba("What is the capital of France?")
    hard = backend.predict_proba(
        "Design a rate limiter for a public API that allows 100 requests per minute per user "
        "across three servers. Compare token bucket and sliding window, and explain the trade-offs."
    )
    assert 0.0 <= easy <= 1.0
    assert 0.0 <= hard <= 1.0
    assert hard > easy
