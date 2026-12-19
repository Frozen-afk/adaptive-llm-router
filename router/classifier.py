"""Complexity router: hashed-embedding baseline plus an optional fine-tuned encoder."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import Settings
from .domains import classify_domain
from .features import difficulty_features

logger = logging.getLogger(__name__)

_BACKEND_NAMES = {"auto", "baseline", "transformer"}
_LOGREG_TYPE = "hashed_embedding_logreg"


@dataclass
class RouteDecision:
    hard_probability: float
    difficulty: str
    tier: str
    model: str
    domain: str
    domain_confidence: float
    backend: str
    threshold: float


class HardnessBackend(Protocol):
    name: str
    info: dict

    def predict_proba(self, text: str) -> float: ...


def length_heuristic_is_hard(text: str, threshold: float) -> bool:
    """Rule baseline: prompts with more tokens than a tuned threshold are hard."""
    return len(text.split()) > threshold


class LinearHardnessBackend:
    """Logistic regression over hashed n-gram features plus length features."""

    name = "baseline"

    def __init__(self, artifact: dict) -> None:
        if artifact.get("type") != _LOGREG_TYPE:
            raise ValueError("baseline artifact has an unknown type")
        self.hash_dim = int(artifact["hash_dim"])
        self.length_features = int(artifact.get("length_features", 6))
        self.weights = [float(weight) for weight in artifact["weights"]]
        self.bias = float(artifact["bias"])
        expected = self.hash_dim + self.length_features
        if len(self.weights) != expected:
            raise ValueError(f"baseline artifact has {len(self.weights)} weights, expected {expected}")
        self.info = {
            "name": self.name,
            "type": _LOGREG_TYPE,
            "hash_dim": self.hash_dim,
            "length_features": self.length_features,
            "metrics": artifact.get("metrics", {}),
            "threshold_tuned_on_validation": artifact.get("threshold"),
        }

    @classmethod
    def from_path(cls, path: Path) -> "LinearHardnessBackend":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def predict_proba(self, text: str) -> float:
        features = difficulty_features(text, dim=self.hash_dim)
        if len(features) != len(self.weights):
            raise ValueError("feature dimension differs from baseline artifact")
        logit = self.bias
        for weight, value in zip(self.weights, features):
            if value:
                logit += weight * value
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_logit = math.exp(logit)
        return exp_logit / (1.0 + exp_logit)


class TransformerHardnessBackend:
    """Fine-tuned sequence classifier (DeBERTa-v3-xsmall in this project)."""

    name = "transformer"

    def __init__(self, model_dir: Path, max_length: int = 192) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError(
                "ROUTER_BACKEND=transformer needs torch and transformers. "
                "Install requirements-train.txt or use ROUTER_BACKEND=baseline."
            ) from exc
        if not model_dir.exists():
            raise FileNotFoundError(f"router model directory not found: {model_dir}")
        self._torch = torch
        self.max_length = max_length
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()
        metrics_path = model_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        self.info = {
            "name": self.name,
            "type": "fine_tuned_encoder",
            "model_dir": str(model_dir),
            "max_length": max_length,
            "metrics": metrics.get("transformer", {}),
        }

    def predict_proba(self, text: str) -> float:
        torch = self._torch
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)[0]
        return float(probabilities[1].item())


def _has_transformer_artifact(model_dir: Path) -> bool:
    if not (model_dir / "config.json").exists():
        return False
    return (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists()


class Router:
    """Choose a model tier and tag the domain for one user prompt."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        backend = settings.router_backend
        if backend not in _BACKEND_NAMES:
            raise ValueError(f"Unknown ROUTER_BACKEND={backend!r}")
        if settings.router_threshold is not None and not 0.0 <= settings.router_threshold <= 1.0:
            raise ValueError("ROUTER_THRESHOLD must be between 0 and 1")
        self.backend = self._load_backend(backend)
        if settings.router_threshold is None:
            tuned = self.backend.info.get("threshold_tuned_on_validation")
            self.threshold = float(tuned) if tuned is not None else 0.5
            self.threshold_source = "artifact"
        else:
            self.threshold = float(settings.router_threshold)
            self.threshold_source = "env"
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("router threshold must be between 0 and 1")

    def _load_backend(self, backend: str) -> HardnessBackend:
        model_dir = self.settings.router_model_dir
        if backend == "transformer":
            return TransformerHardnessBackend(model_dir, self.settings.router_max_length)
        if backend == "baseline":
            return LinearHardnessBackend.from_path(self.settings.router_baseline_path)
        if _has_transformer_artifact(model_dir):
            try:
                return TransformerHardnessBackend(model_dir, self.settings.router_max_length)
            except Exception as exc:  # fall back cleanly when optional deps are absent
                logger.warning("Transformer router unavailable (%s); using baseline.", exc)
        return LinearHardnessBackend.from_path(self.settings.router_baseline_path)

    def decide(self, text: str, threshold: float | None = None) -> RouteDecision:
        threshold = self.threshold if threshold is None else float(threshold)
        hard_probability = self.backend.predict_proba(text)
        is_hard = hard_probability >= threshold
        domain, domain_confidence, _scores = classify_domain(text)
        return RouteDecision(
            hard_probability=float(hard_probability),
            difficulty="hard" if is_hard else "simple",
            tier="strong" if is_hard else "small",
            model=self.settings.strong_model if is_hard else self.settings.small_model,
            domain=domain,
            domain_confidence=float(domain_confidence),
            backend=self.backend.name,
            threshold=threshold,
        )

    def info(self) -> dict:
        return {
            "backend": self.backend.name,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "small_model": self.settings.small_model,
            "strong_model": self.settings.strong_model,
            "details": self.backend.info,
        }
