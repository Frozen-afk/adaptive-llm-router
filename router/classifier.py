"""Complexity router: hashed-embedding baseline plus an optional fine-tuned encoder."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import Settings
from .domains import classify_domain
from .features import difficulty_features

logger = logging.getLogger(__name__)

_BACKEND_NAMES = {"auto", "baseline", "transformer", "onnx"}
_LOGREG_TYPE = "hashed_embedding_logreg"


def _token_to_id(tokenizer: Any, token: str, attribute: str) -> int:
    """Resolve a special-token id from a tokenizer vocabulary."""
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if callable(token_to_id):
        try:
            value = token_to_id(token)
        except Exception:
            value = None
        if value is not None:
            return int(value)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        try:
            value = convert(token)
        except Exception:
            value = None
        unknown = getattr(tokenizer, "unk_token_id", None)
        if value is not None and (unknown is None or value != unknown):
            return int(value)
    value = getattr(tokenizer, attribute, None)
    if value is not None:
        return int(value)
    raise ValueError(f"cannot resolve {token} id from tokenizer vocabulary")


def encode_texts_head_tail(tokenizer: Any, texts: list[str], max_length: int) -> dict[str, list[list[int]]]:
    """Tokenize ``texts`` and keep both the start and end of long prompts.

    Every sequence is wrapped as ``[CLS] + ids + [SEP]``. The two special
    tokens are resolved from the tokenizer vocabulary and reserved from
    ``max_length``. The remaining budget is split between the head and the
    tail, then the batch is padded. Works with Hugging Face tokenizers and the
    small ``FastTokenizerAdapter`` below.
    """
    max_length = max(8, int(max_length))
    cls_id = _token_to_id(tokenizer, "[CLS]", "cls_token_id")
    sep_id = _token_to_id(tokenizer, "[SEP]", "sep_token_id")
    budget = max(1, max_length - 2)
    head = budget // 2
    tail = budget - head
    ids_batch: list[list[int]] = []
    for text in texts:
        try:
            ids = list(tokenizer.encode(text, add_special_tokens=False, truncation=False))
        except TypeError:
            ids = list(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) > budget:
            ids = ids[:head] + (ids[-tail:] if tail else [])
        ids_batch.append([cls_id] + ids + [sep_id])
    width = max((len(ids) for ids in ids_batch), default=0)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        try:
            pad_id = _token_to_id(tokenizer, "[PAD]", "pad_token_id")
        except ValueError:
            pad_id = 0
    encoded: dict[str, list[list[int]]] = {
        "input_ids": [ids + [int(pad_id)] * (width - len(ids)) for ids in ids_batch],
        "attention_mask": [[1] * len(ids) + [0] * (width - len(ids)) for ids in ids_batch],
    }
    model_inputs = getattr(tokenizer, "model_input_names", None) or []
    if "token_type_ids" in model_inputs:
        encoded["token_type_ids"] = [[0] * width for _ in ids_batch]
    return encoded


class FastTokenizerAdapter:
    """Minimal tokenizer interface over ``tokenizers.Tokenizer`` (no Torch)."""

    def __init__(self, tokenizer: Any, pad_token_id: int | None = None) -> None:
        self._tokenizer = tokenizer
        self.model_input_names = ["input_ids", "attention_mask"]
        self.cls_token_id = self.token_to_id("[CLS]")
        self.sep_token_id = self.token_to_id("[SEP]")
        if self.cls_token_id is None or self.sep_token_id is None:
            raise ValueError("tokenizer vocabulary is missing [CLS] or [SEP]")
        if pad_token_id is None:
            for token in ("[PAD]", "<pad>", "[pad]"):
                pad_token_id = self.token_to_id(token)
                if pad_token_id is not None:
                    break
        self.pad_token_id = 0 if pad_token_id is None else int(pad_token_id)

    def token_to_id(self, token: str) -> int | None:
        try:
            value = self._tokenizer.token_to_id(token)
        except Exception:
            value = None
        return None if value is None else int(value)

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        # The head+tail path wraps [CLS] and [SEP] itself; keep this helper
        # content-only so PyTorch and ONNX receive identical token ids.
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return list(encoding.ids)

    def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
        return [self.cls_token_id] + list(ids) + [self.sep_token_id]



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

    def __init__(self, model_dir: Path, max_length: int | None = None) -> None:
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
        metrics_path = model_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        trained = metrics.get("transformer", {})
        # Prefer the trained truncation length recorded in metrics.json. An
        # explicit max_length or ROUTER_MAX_LENGTH can still override it.
        trained_max_length = trained.get("max_length")
        if max_length is not None:
            self.max_length = int(max_length)
        elif trained_max_length is not None:
            self.max_length = int(trained_max_length)
        else:
            self.max_length = 192
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()
        self.info = {
            "name": self.name,
            "type": "fine_tuned_encoder",
            "model_dir": str(model_dir),
            "max_length": self.max_length,
            "threshold_tuned_on_validation": trained.get("threshold"),
            "metrics": trained,
        }

    def predict_proba(self, text: str) -> float:
        torch = self._torch
        encoded = encode_texts_head_tail(self.tokenizer, [text], self.max_length)
        tensors = {name: torch.tensor(values, dtype=torch.long) for name, values in encoded.items()}
        with torch.inference_mode():
            logits = self.model(**tensors).logits
            probabilities = torch.softmax(logits, dim=-1)[0]
        return float(probabilities[1].item())


class OnnxHardnessBackend:
    """Fine-tuned encoder exported to ONNX Runtime.

    Prefers the float32 export (``model.onnx``) because it matches PyTorch
    logits. ``model_int8.onnx`` is only a fallback: dynamic INT8 quantization
    changes DeBERTa logits enough to flip routes. Uses head+tail truncation
    and reads ``max_length`` plus the validation-tuned threshold from
    ``metrics.json``, like the PyTorch backend. ``session`` and ``tokenizer``
    can be injected for offline unit tests.
    """

    name = "onnx"

    def __init__(
        self,
        model_dir: Path,
        max_length: int | None = None,
        session: Any = None,
        tokenizer: Any = None,
        intra_op_num_threads: int = 1,
    ) -> None:
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(f"router model directory not found: {model_dir}")
        self.model_dir = model_dir
        metrics_path = model_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        trained = metrics.get("transformer", {})
        if max_length is not None:
            self.max_length = int(max_length)
        else:
            self.max_length = int(trained.get("max_length", 256))
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "ROUTER_BACKEND=onnx needs onnxruntime. Install requirements-onnx.txt "
                    "or use ROUTER_BACKEND=baseline."
                ) from exc
            candidates = [model_dir / "model.onnx", model_dir / "model_int8.onnx"]
            self.model_path = next((path for path in candidates if path.exists()), None)
            if self.model_path is None:
                raise FileNotFoundError(f"no ONNX router model found in {model_dir}")
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = max(1, int(intra_op_num_threads))
            session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        else:
            self.model_path = model_dir / "model.onnx"
        self.session = session
        if tokenizer is None:
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "ROUTER_BACKEND=onnx needs the tokenizers package. Install requirements-onnx.txt "
                    "or use ROUTER_BACKEND=baseline."
                ) from exc
            tokenizer_path = model_dir / "tokenizer.json"
            if not tokenizer_path.exists():
                raise FileNotFoundError(f"router tokenizer.json not found in {model_dir}")
            tokenizer = FastTokenizerAdapter(Tokenizer.from_file(str(tokenizer_path)))
        self.tokenizer = tokenizer
        self._input_names = [item.name for item in session.get_inputs()] if hasattr(session, "get_inputs") else [
            "input_ids", "attention_mask"
        ]
        self.info = {
            "name": self.name,
            "type": "onnx_encoder",
            "model_dir": str(model_dir),
            "model_file": self.model_path.name,
            "max_length": self.max_length,
            "threshold_tuned_on_validation": trained.get("threshold"),
            "metrics": trained,
        }

    def predict_proba(self, text: str) -> float:
        encoded = encode_texts_head_tail(self.tokenizer, [text], self.max_length)
        feeds: dict[str, Any] = {name: encoded[name] for name in self._input_names if name in encoded}
        try:
            import numpy as np

            feeds = {name: np.asarray(values, dtype=np.int64) for name, values in feeds.items()}
        except ImportError:
            pass  # injected fake sessions accept plain lists
        outputs = self.session.run(None, feeds)
        raw_logits = outputs[0][0]
        logits = raw_logits.tolist() if hasattr(raw_logits, "tolist") else list(raw_logits)
        top = max(float(value) for value in logits)
        exps = [math.exp(float(value) - top) for value in logits]
        total = sum(exps)
        return float(exps[1] / total) if len(exps) > 1 and total else 0.0


def _has_transformer_artifact(model_dir: Path) -> bool:
    if not (model_dir / "config.json").exists():
        return False
    return (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists()


def _has_onnx_artifact(model_dir: Path) -> bool:
    return (
        (model_dir / "model.onnx").exists() or (model_dir / "model_int8.onnx").exists()
    ) and (model_dir / "tokenizer.json").exists()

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
        if backend == "onnx":
            return OnnxHardnessBackend(
                model_dir,
                self.settings.router_max_length,
                intra_op_num_threads=self.settings.onnx_intra_op_threads,
            )
        if backend == "transformer":
            return TransformerHardnessBackend(model_dir, self.settings.router_max_length)
        if backend == "baseline":
            return LinearHardnessBackend.from_path(self.settings.router_baseline_path)
        # auto: fastest trained artifact first, then PyTorch encoder, then baseline.
        if _has_onnx_artifact(model_dir):
            try:
                return OnnxHardnessBackend(
                    model_dir,
                    self.settings.router_max_length,
                    intra_op_num_threads=self.settings.onnx_intra_op_threads,
                )
            except Exception as exc:  # optional dependency or broken export
                logger.warning("ONNX router unavailable (%s); trying other backends.", exc)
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
