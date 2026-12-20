"""Cache text embedders.

The default is the zero-dependency hashed lexical embedding. Setting
``CACHE_EMBEDDER=onnx`` selects an optional local sentence-embedding model
(ONNX Runtime + a tokenizer.json). No model weights are shipped in the repo.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Protocol

from .config import Settings
from .features import hash_embed


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Signed feature-hashing lexical embedding (default, offline)."""

    name = "hash"

    def __init__(self, dim: int = 512) -> None:
        if dim < 8:
            raise ValueError("embedding dimension must be at least 8")
        self.dim = int(dim)

    def embed(self, text: str) -> list[float]:
        return hash_embed(text, dim=self.dim)


class OnnxSentenceEmbedder:
    """Mean-pooled sentence embeddings from a local ONNX encoder.

    Expected files in ``model_dir``: ``tokenizer.json`` and either
    ``model_quantized.onnx`` or ``model.onnx``. The model must return token
    embeddings (``last_hidden_state``) as its first output. ``session`` and
    ``tokenizer`` can be injected to test this path without ONNX Runtime.
    """

    name = "onnx"

    def __init__(
        self,
        model_dir: Path,
        max_length: int = 256,
        session: Any = None,
        tokenizer: Any = None,
        dim: int | None = None,
        intra_op_num_threads: int = 1,
    ) -> None:
        model_dir = Path(model_dir)
        self.model_dir = model_dir
        self.max_length = int(max_length)
        if session is None:
            if not model_dir.exists():
                raise FileNotFoundError(
                    f"cache ONNX model directory not found: {model_dir}. "
                    "Set CACHE_ONNX_MODEL_DIR to a downloaded sentence model, or use CACHE_EMBEDDER=hash."
                )
            candidates = [model_dir / "model_quantized.onnx", model_dir / "model.onnx"]
            self.model_path = next((path for path in candidates if path.exists()), None)
            if self.model_path is None:
                raise FileNotFoundError(
                    f"no model_quantized.onnx or model.onnx in {model_dir}; use CACHE_EMBEDDER=hash or add the model"
                )
            try:
                import onnxruntime as ort
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "CACHE_EMBEDDER=onnx needs onnxruntime. Install requirements-onnx.txt "
                    "or use CACHE_EMBEDDER=hash."
                ) from exc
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
            if not model_dir.exists():
                raise FileNotFoundError(
                    f"cache ONNX model directory not found: {model_dir}. "
                    "Set CACHE_ONNX_MODEL_DIR to a downloaded sentence model, or use CACHE_EMBEDDER=hash."
                )
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "CACHE_EMBEDDER=onnx needs the tokenizers package. Install requirements-onnx.txt "
                    "or use CACHE_EMBEDDER=hash."
                ) from exc
            tokenizer_path = model_dir / "tokenizer.json"
            if not tokenizer_path.exists():
                raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=self.max_length)
            tokenizer.no_padding()
        self.tokenizer = tokenizer
        self._input_names = (
            [item.name for item in session.get_inputs()]
            if hasattr(session, "get_inputs")
            else ["input_ids", "attention_mask"]
        )
        inferred_dim = dim
        if inferred_dim is None and hasattr(session, "get_outputs"):
            try:
                shape = session.get_outputs()[0].shape
                if shape and isinstance(shape[-1], int):
                    inferred_dim = int(shape[-1])
            except Exception:
                inferred_dim = None
        # all-MiniLM-L6-v2 is 384-dimensional; tests inject dim explicitly.
        self.dim = int(inferred_dim) if inferred_dim is not None else 384

    def embed(self, text: str) -> list[float]:
        encoding = self.tokenizer.encode(text)
        if hasattr(encoding, "ids"):
            ids = list(encoding.ids)
            mask = list(getattr(encoding, "attention_mask", [1] * len(ids)))
            type_ids = list(getattr(encoding, "type_ids", [0] * len(ids)))
        elif isinstance(encoding, dict):
            ids = list(encoding["ids"])
            mask = list(encoding.get("attention_mask", [1] * len(ids)))
            type_ids = list(encoding.get("type_ids", [0] * len(ids)))
        else:
            ids = [int(value) for value in encoding]
            mask = [1] * len(ids)
            type_ids = [0] * len(ids)
        if not ids:
            return [0.0] * self.dim
        raw_feeds: dict[str, list[list[int]]] = {
            "input_ids": [ids],
            "attention_mask": [mask],
            "token_type_ids": [type_ids],
        }
        feeds: dict[str, Any] = {name: raw_feeds[name] for name in self._input_names if name in raw_feeds}
        try:
            import numpy as np
        except ImportError:  # pragma: no cover - onnxruntime always installs numpy
            np = None
        if np is not None:
            array_feeds = {name: np.asarray(values, dtype=np.int64) for name, values in feeds.items()}
            outputs = self.session.run(None, array_feeds)
            array = np.asarray(outputs[0], dtype=np.float32)
            if array.ndim == 3:
                token_vectors = array[0]
                mask_array = np.asarray(mask[: token_vectors.shape[0]], dtype=np.float32)
                if mask_array.size < token_vectors.shape[0]:
                    mask_array = np.pad(mask_array, (0, token_vectors.shape[0] - mask_array.size))
                total = float(mask_array.sum())
                if total <= 0.0:
                    return [0.0] * self.dim
                pooled_array = (token_vectors[: mask_array.size] * mask_array[:, None]).sum(axis=0) / total
            elif array.ndim == 2:
                pooled_array = array[0]
            elif array.ndim == 1:
                pooled_array = array
            else:
                return [0.0] * self.dim
            norm = float(np.linalg.norm(pooled_array))
            if not np.isfinite(norm) or norm == 0.0:
                return pooled_array.astype(float).tolist()
            return (pooled_array / norm).astype(float).tolist()
        outputs = self.session.run(None, feeds)
        raw = outputs[0]
        data = raw.tolist() if hasattr(raw, "tolist") else raw
        if (
            isinstance(data, list)
            and len(data) == 1
            and isinstance(data[0], list)
            and data[0]
            and isinstance(data[0][0], list)
        ):
            token_vectors = data[0]
            pooled = [0.0] * len(token_vectors[0])
            count = 0
            for vector, keep in zip(token_vectors, mask):
                if not keep:
                    continue
                count += 1
                for index, value in enumerate(vector):
                    pooled[index] += float(value)
            if count:
                pooled = [value / count for value in pooled]
        else:
            pooled = [float(value) for value in (data[0] if data and isinstance(data[0], list) else data)]
        norm = math.sqrt(sum(value * value for value in pooled))
        if norm == 0.0:
            return pooled
        return [value / norm for value in pooled]


def make_embedder(settings: Settings) -> Embedder:
    name = settings.cache_embedder.strip().lower()
    if name == "hash":
        return HashEmbedder(dim=settings.cache_embedding_dim)
    if name == "onnx":
        return OnnxSentenceEmbedder(
            settings.cache_onnx_model_dir,
            max_length=settings.cache_onnx_max_length,
            intra_op_num_threads=settings.onnx_intra_op_threads,
        )
    raise ValueError(f"Unknown CACHE_EMBEDDER={settings.cache_embedder!r}; use 'hash' or 'onnx'")
