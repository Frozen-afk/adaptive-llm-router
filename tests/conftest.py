"""Shared test fixtures. No network, no real provider and no paid keys are needed."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.config import ROOT, Settings
from router.features import LENGTH_FEATURES, ROUTER_HASH_DIM


def write_baseline(
    path,
    *,
    length_weight: float = 200.0,
    bias: float = -8.0,
    threshold: float = 0.5,
    hash_dim: int = ROUTER_HASH_DIM,
) -> "object":
    """Write a tiny deterministic baseline: logit = token_count - 8."""
    weights = [0.0] * (hash_dim + LENGTH_FEATURES)
    weights[hash_dim + 1] = length_weight
    artifact = {
        "type": "hashed_embedding_logreg",
        "version": 1,
        "hash_dim": hash_dim,
        "length_features": LENGTH_FEATURES,
        "weights": weights,
        "bias": bias,
        "threshold": threshold,
        "metrics": {"note": "synthetic test artifact"},
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


@pytest.fixture
def baseline_path(tmp_path):
    return write_baseline(tmp_path / "router_baseline.json")


@pytest.fixture
def settings(tmp_path, baseline_path):
    return Settings(
        provider="mock",
        small_model="mock-small",
        strong_model="mock-strong",
        router_backend="baseline",
        router_model_dir=tmp_path / "missing_transformer",
        router_baseline_path=baseline_path,
        router_threshold=0.5,
        cache_threshold=0.86,
        cache_ttl_seconds=3600.0,
        cache_max_entries=64,
        cache_embedding_dim=512,
        pricing_path=ROOT / "config" / "prices.json",
        mock_small_latency_ms=0.0,
        mock_strong_latency_ms=0.0,
        db_path=tmp_path / "router.db",
        static_dir=ROOT / "router" / "static",
    )


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def make_client(settings: Settings):
    """Build a second client with modified settings (caller must use a context manager)."""

    def factory(**overrides):
        return TestClient(create_app(replace(settings, **overrides)))

    return factory
