"""Tests for Phase 2: head+tail encoding, ONNX paths, semantic guard and prompts."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from router.cache import SemanticCache
from router.classifier import (
    FastTokenizerAdapter,
    OnnxHardnessBackend,
    encode_texts_head_tail,
)
from router.config import ROOT, Settings
from router.embeddings import HashEmbedder, OnnxSentenceEmbedder, make_embedder
from router.features import cache_guard, hash_embed


class FakeTokenizer:
    pad_token_id = 0
    cls_token_id = 99
    sep_token_id = 98
    model_input_names = ["input_ids", "attention_mask"]

    def encode(self, text, add_special_tokens=True, truncation=False):
        return [int(part[1:]) for part in text.split()]

    def build_inputs_with_special_tokens(self, ids):
        return [99] + list(ids) + [98]


def test_head_tail_truncation_keeps_start_and_end() -> None:
    tokenizer = FakeTokenizer()
    text = " ".join(f"t{index}" for index in range(1, 13))
    encoded = encode_texts_head_tail(tokenizer, [text], max_length=10)
    # 2 special tokens leave a budget of 8: 4 from the head and 4 from the tail.
    assert encoded["input_ids"] == [[99, 1, 2, 3, 4, 9, 10, 11, 12, 98]]
    assert encoded["attention_mask"] == [[1] * 10]
    short = encode_texts_head_tail(tokenizer, ["t1 t2"], max_length=10)
    assert short["input_ids"] == [[99, 1, 2, 98]]
    batch = encode_texts_head_tail(tokenizer, ["t1 t2", "t1 t2 t3"], max_length=10)
    assert batch["input_ids"][0] == [99, 1, 2, 98, 0]
    assert batch["attention_mask"][0] == [1, 1, 1, 1, 0]


def test_special_tokens_are_wrapped_and_pytorch_onnx_ids_match() -> None:
    class VocabTokenizer:
        pad_token_id = 0
        cls_token_id = 1
        sep_token_id = 2
        model_input_names = ["input_ids", "attention_mask", "token_type_ids"]

        def token_to_id(self, token):
            return {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2}.get(token)

        def encode(self, text, add_special_tokens=False, truncation=False):
            return [int(part[1:]) + 10 for part in text.split()]

    class RawFastTokenizer:
        def token_to_id(self, token):
            return {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2}.get(token)

        def encode(self, text, add_special_tokens=False):
            return SimpleNamespace(ids=[int(part[1:]) + 10 for part in text.split()])

    hf_tokenizer = VocabTokenizer()
    onnx_tokenizer = FastTokenizerAdapter(RawFastTokenizer())
    assert onnx_tokenizer.cls_token_id == 1 and onnx_tokenizer.sep_token_id == 2
    text = " ".join(f"t{index}" for index in range(1, 15))
    hf_encoded = encode_texts_head_tail(hf_tokenizer, [text], max_length=10)
    onnx_encoded = encode_texts_head_tail(onnx_tokenizer, [text], max_length=10)
    assert hf_encoded["input_ids"] == onnx_encoded["input_ids"]
    assert hf_encoded["attention_mask"] == onnx_encoded["attention_mask"]
    ids = hf_encoded["input_ids"][0]
    assert ids[0] == hf_tokenizer.cls_token_id == 1
    assert ids[-1] == hf_tokenizer.sep_token_id == 2
    assert len(ids) == 10  # 2 special tokens + 8 content tokens (4 head + 4 tail)
    short = encode_texts_head_tail(hf_tokenizer, ["t1 t2"], max_length=10)
    assert short["input_ids"] == [[1, 11, 12, 2]]


def test_onnx_router_backend_reads_metrics_and_scores(tmp_path) -> None:
    model_dir = tmp_path / "encoder"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "metrics.json").write_text(
        json.dumps({"transformer": {"threshold": 0.67, "max_length": 96}}), encoding="utf-8"
    )

    class FakeSession:
        def __init__(self):
            self.feeds = None

        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, output_names, feeds):
            self.feeds = feeds
            return [[[-1.0, 1.0]]]

    session = FakeSession()
    backend = OnnxHardnessBackend(model_dir, session=session, tokenizer=FakeTokenizer())
    assert backend.max_length == 96
    assert backend.info["max_length"] == 96
    assert backend.info["threshold_tuned_on_validation"] == 0.67
    probability = backend.predict_proba("t1 t2")
    assert probability == pytest.approx(1.0 / (1.0 + math.exp(-2.0)), abs=1e-6)
    assert session.feeds is not None


def test_onnx_cache_embedder_mean_pools_and_normalizes() -> None:
    class FakeSentenceTokenizer:
        def encode(self, text):
            return SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 0], type_ids=[0, 0, 0])

    class FakeSentenceSession:
        def get_inputs(self):
            return [
                SimpleNamespace(name="input_ids"),
                SimpleNamespace(name="attention_mask"),
                SimpleNamespace(name="token_type_ids"),
            ]

        def get_outputs(self):
            return [SimpleNamespace(shape=["batch", "sequence", 3])]

        def run(self, output_names, feeds):
            return [[[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [99.0, 99.0, 99.0]]]]

    embedder = OnnxSentenceEmbedder(
        Path("unused"),
        session=FakeSentenceSession(),
        tokenizer=FakeSentenceTokenizer(),
    )
    assert embedder.name == "onnx"
    assert embedder.dim == 3
    vector = embedder.embed("anything")
    assert vector == pytest.approx([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0])
    assert sum(value * value for value in vector) == pytest.approx(1.0)

    class EmptyTokenizer:
        def encode(self, text):
            return SimpleNamespace(ids=[], attention_mask=[], type_ids=[])

    empty_embedder = OnnxSentenceEmbedder(
        Path("unused"), session=FakeSentenceSession(), tokenizer=EmptyTokenizer()
    )
    assert empty_embedder.embed("") == [0.0, 0.0, 0.0]


def test_embedder_factory_defaults_to_hash_and_errors_clearly(tmp_path) -> None:
    default = make_embedder(Settings(cache_embedding_dim=64))
    assert isinstance(default, HashEmbedder)
    assert default.name == "hash" and default.dim == 64
    with pytest.raises(ValueError):
        make_embedder(Settings(cache_embedder="unknown"))
    with pytest.raises(FileNotFoundError):
        make_embedder(Settings(cache_embedder="onnx", cache_onnx_model_dir=tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        OnnxSentenceEmbedder(tmp_path / "missing")


def test_semantic_cache_mode_blocks_lexical_swaps_but_allows_paraphrase() -> None:
    cache = SemanticCache(
        threshold=0.86,
        ttl_seconds=60,
        max_entries=10,
        dim=8,
        strict_guard=False,
    )
    france = "what is the capital of france?"
    germany = "what is the capital of germany?"
    unit = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    near_swap = [0.99, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cache.put(
        "auto", "{}", unit, {"answer": "Paris"},
        guard=cache_guard(france),
        lexical_embedding=hash_embed(france, dim=64),
    )
    # The neural vectors are very close, but the lexical vectors are also close
    # (0.775), so the content-token guard must block the entity swap.
    blocked = cache.lookup(
        "auto", "{}", near_swap,
        guard=cache_guard(germany),
        lexical_embedding=hash_embed(germany, dim=64),
    )
    assert blocked is None

    # A true paraphrase with low lexical overlap may hit on the neural vector.
    base = "What is the difference between TCP and UDP?"
    paraphrase = "How do TCP and UDP compare?"
    cache.put(
        "auto", "{}", unit, {"answer": "TCP is reliable; UDP is not."},
        guard=cache_guard(base),
        lexical_embedding=hash_embed(base, dim=64),
    )
    hit = cache.lookup(
        "auto", "{}", [0.98, 0.19, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        guard=cache_guard(paraphrase),
        lexical_embedding=hash_embed(paraphrase, dim=64),
    )
    assert hit is not None and hit.payload["answer"] == "TCP is reliable; UDP is not."

    # Strict (default hash) mode keeps requiring identical content tokens.
    strict = SemanticCache(threshold=0.86, ttl_seconds=60, max_entries=10, dim=8)
    strict.put("auto", "{}", unit, {"answer": "TCP"}, guard=cache_guard(base))
    assert strict.lookup("auto", "{}", unit, guard=cache_guard(paraphrase)) is None


def test_prompts_include_semantic_paraphrases_and_hard_negatives() -> None:
    rows = [json.loads(line) for line in (ROOT / "evals" / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {row["id"] for row in rows}
    assert len(rows) == 161 and len(ids) == 161
    pair_types = {}
    for row in rows:
        pair_types[row.get("pair_type")] = pair_types.get(row.get("pair_type"), 0) + 1
        assert row.get("reference") and row.get("key_points")
    assert pair_types["near_duplicate"] == 21
    assert pair_types["semantic_paraphrase"] == 10
    assert pair_types["hard_negative"] == 10
    # The two required lowercase hard-negative groups must have different guards.
    by_id = {row["id"]: row for row in rows}
    for left, right in (
        ("hn01a", "hn01b"), ("hn02a", "hn02b"), ("hn09a", "hn09b"), ("hn10a", "hn10b")
    ):
        assert cache_guard(by_id[left]["prompt"]) != cache_guard(by_id[right]["prompt"])
    # Case-only repeat shares a guard with its base prompt.
    assert cache_guard(by_id["b001"]["prompt"]) == cache_guard(by_id["v021"]["prompt"])


def test_pareto_flags_collapse_duplicates_and_drop_dominated() -> None:
    spec = importlib.util.spec_from_file_location("run_evals_pareto", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    points = [
        {"total_cost_usd": 0.10, "quality_mean": 50.0},
        {"total_cost_usd": 0.10, "quality_mean": 50.0},
        {"total_cost_usd": 0.10, "quality_mean": 40.0},
        {"total_cost_usd": 0.05, "quality_mean": 45.0},
        {"total_cost_usd": 0.20, "quality_mean": 60.0},
    ]
    flags = module.pareto_efficient_flags(points)
    assert flags == [True, False, False, True, True]
