"""Regression tests for the technical-review fixes (Phases 1-3)."""

from __future__ import annotations

import importlib.util
import json
import sys

from router.cache import SemanticCache, guard_compatible
from router.config import ROOT, Settings
from router.features import cache_guard, cache_guard_messages, hash_embed
from router.providers import OpenAICompatibleProvider, mock_answer
from router.storage import RequestLog


def _embed(text: str) -> list[float]:
    return hash_embed(text, dim=64)


def test_lowercase_entity_and_noun_swaps_do_not_collide() -> None:
    cache = SemanticCache(threshold=0.70, ttl_seconds=60, max_entries=10, dim=64)
    pairs = [
        ("what is the capital of france?", "what is the capital of germany?"),
        ("write a python function to reverse a string", "write a python function to reverse a list"),
        ("write a python function to reverse a string", "reverse a list in python"),
    ]
    for original, negative in pairs:
        cache.clear()
        assert cache_guard(original) != cache_guard(negative)
        cache.put("auto", "{}", _embed(original), {"answer": "cached"}, guard=cache_guard(original))
        assert cache.lookup("auto", "{}", _embed(negative), guard=cache_guard(negative)) is None


def test_guard_normalizes_hyphens_and_blocks_near_subsets() -> None:
    assert cache_guard("Explain the trade-offs.") == cache_guard("Explain the tradeoffs.")
    entry = cache_guard("How do I reverse a list in Python?")
    query = cache_guard("write a python function to reverse a list")
    query_lexical = tuple(_embed("write a python function to reverse a list"))
    assert not guard_compatible(False, entry, query, None, query_lexical, 0.70)
    short = cache_guard("Explain photosynthesis.")
    longer = cache_guard("Explain photosynthesis in plants during daylight with examples.")
    assert guard_compatible(False, short, longer, None, tuple(_embed("longer")), 0.70)


def test_guard_covers_name_swaps_system_messages_and_case() -> None:
    assert cache_guard("France is known for what?") != cache_guard("Germany is known for what?")
    assert "france" in cache_guard("France is known for what?")[3]
    assert cache_guard("What is the capital of France?") == cache_guard("what is the capital of france?")
    assert cache_guard("Compare Python and Java") != cache_guard("Explain Python and Java")

    json_messages = [
        {"role": "system", "content": "Reply in JSON."},
        {"role": "user", "content": "List three benefits of exercise."},
    ]
    french_messages = [
        {"role": "system", "content": "Reply in French."},
        {"role": "user", "content": "List three benefits of exercise."},
    ]
    assert cache_guard_messages(json_messages) != cache_guard_messages(french_messages)

    pg_messages = [
        {"role": "user", "content": "Let's discuss PostgreSQL."},
        {"role": "assistant", "content": "Sure."},
        {"role": "user", "content": "How do I tune its memory?"},
    ]
    mysql_messages = [
        {"role": "user", "content": "Let's discuss MySQL."},
        {"role": "assistant", "content": "Sure."},
        {"role": "user", "content": "How do I tune its memory?"},
    ]
    assert cache_guard_messages(pg_messages) != cache_guard_messages(mysql_messages)


def test_paraphrase_with_light_filler_still_hits() -> None:
    cache = SemanticCache(threshold=0.86, ttl_seconds=60, max_entries=10, dim=64)
    original = "What is the capital of France?"
    paraphrase = "What's the capital city of France?"
    assert cache_guard(original) == cache_guard(paraphrase)
    cache.put("auto", "{}", _embed(original), {"answer": "Paris"}, guard=cache_guard(original))
    hit = cache.lookup("auto", "{}", _embed(paraphrase), guard=cache_guard(paraphrase))
    assert hit is not None and hit.payload == {"answer": "Paris"}


def test_cache_stores_unit_vectors_and_scoped_buckets() -> None:
    cache = SemanticCache(threshold=0.8, ttl_seconds=60, max_entries=10, dim=64)
    text = "What is the capital of France?"
    vector = [value * 5.0 for value in _embed(text)]
    cache.put("auto", "{}", vector, {"answer": "Paris"}, guard=cache_guard(text))
    entry = next(iter(cache._entries.values()))
    norm = sum(value * value for value in entry.embedding) ** 0.5
    assert norm == 1.0 or abs(norm - 1.0) < 1e-9
    cache.put("other", "{}", _embed(text), {"answer": "Other"}, guard=cache_guard(text))
    assert cache.stats()["buckets"] == 2
    hit = cache.lookup("auto", "{}", _embed(text), guard=cache_guard(text))
    assert hit is not None and hit.similarity >= 0.999
    assert cache.stats()["entries"] == 2
    cache.clear()
    assert cache.stats()["buckets"] == 0


def test_transformer_backend_exposes_trained_threshold_and_max_length(tmp_path, monkeypatch) -> None:
    import router.classifier as classifier

    model_dir = tmp_path / "encoder"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "metrics.json").write_text(
        json.dumps({"transformer": {"threshold": 0.67, "max_length": 96}}), encoding="utf-8"
    )

    class FakeModel:
        def eval(self):
            return self

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path):
            return FakeModel()

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", FakeTokenizer.from_pretrained)
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", FakeAutoModel.from_pretrained
    )
    backend = classifier.TransformerHardnessBackend(model_dir)
    assert backend.max_length == 96
    assert backend.info["max_length"] == 96
    assert backend.info["threshold_tuned_on_validation"] == 0.67


def test_train_answer_has_no_504_contradiction() -> None:
    prompt = "A train travels 240 km in 2.5 hours. It then speeds up by 20% for 3 hours."
    answer = mock_answer(prompt, "strong", "math")
    assert "585.6 km" in answer
    assert "504 km" not in answer


def test_passthrough_uses_openai_base_unless_model_is_small() -> None:
    settings = Settings(
        provider="openai",
        openai_base_url="https://api.openai.com/v1",
        openai_api_key="openai-key",
        small_base_url="http://localhost:11434/v1",
        small_api_key="ollama-key",
        strong_base_url="https://strong.example/v1",
        strong_api_key="strong-key",
        small_model="llama3.2:3b",
        strong_model="gpt-4o",
    )
    provider = OpenAICompatibleProvider(settings)
    assert provider._endpoint_for("llama3.2:3b") == ("http://localhost:11434/v1", "ollama-key")
    assert provider._endpoint_for("gpt-4.1-mini") == ("https://api.openai.com/v1", "openai-key")
    # Explicit passthrough of the configured strong model honors its endpoint.
    assert provider._endpoint_for("gpt-4o") == ("https://strong.example/v1", "strong-key")
    # Router-driven tiers still honor per-tier overrides.
    assert provider._endpoint_for("gpt-4o", tier="strong") == ("https://strong.example/v1", "strong-key")
    assert provider._endpoint_for("llama3.2:3b", tier="small") == ("http://localhost:11434/v1", "ollama-key")


def test_judge_json_parser_handles_braces_in_reason() -> None:
    spec = importlib.util.spec_from_file_location("eval_judge", ROOT / "evals" / "judge.py")
    judge_module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(judge_module)
    parsed = judge_module.parse_judge_json(
        'Here is my verdict: {"score": 87, "reason": "Uses {braces} and says \\"ok\\" inside."} done'
    )
    assert parsed["score"] == 87
    assert "{braces}" in parsed["reason"]
    assert judge_module.parse_judge_json('{"score": 50, "reason": "plain"}')["score"] == 50
    try:
        judge_module.parse_judge_json("not json")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid judge output should raise")


def test_judge_describe_counts_real_cache_hits() -> None:
    spec = importlib.util.spec_from_file_location("eval_judge", ROOT / "evals" / "judge.py")
    judge_module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(judge_module)

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"score": 90, "reason": "good}"}'}}]}

    class FakeClient:
        def post(self, *args, **kwargs):
            return FakeResponse()

    judge = judge_module.Judge(mode="llm", model="fake-judge")
    judge._client = FakeClient()
    first = judge.score("prompt", "answer", "reference", [])
    assert judge.describe()["cache_entries"] == 1
    assert judge.describe()["cache_hits"] == 0
    assert judge.score("prompt", "answer", "reference", []) == first
    description = judge.describe()
    assert description["calls"] == 1
    assert description["cache_entries"] == 1
    assert description["cache_hits"] == 1


def test_summary_percentiles_use_bounded_recent_window(tmp_path) -> None:
    log = RequestLog(tmp_path / "requests.db")
    try:
        for index in range(1, 6):
            log.record(
                {
                    "created_at": float(index),
                    "request_id": f"id-{index}",
                    "requested_model": "auto",
                    "routed_model": "mock-small",
                    "route": "small",
                    "cache_hit": 0,
                    "routing_ms": float(index),
                    "latency_ms": float(index),
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "cost_usd": 0.0,
                    "always_frontier_cost_usd": 0.0,
                    "cost_saved_usd": 0.0,
                }
            )
        full = log.summary()
        windowed = log.summary(window_rows=3)
        assert full["stats_window_rows"] == 2000
        assert full["latency_p50_ms"] == 3.0
        assert windowed["stats_window_rows"] == 3
        assert windowed["latency_p50_ms"] == 4.0
        assert windowed["total_requests"] == 5
    finally:
        log.close()


def test_eval_strong_calls_exclude_cache_hits() -> None:
    spec = importlib.util.spec_from_file_location("run_evals_module", ROOT / "evals" / "run_evals.py")
    evals_module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = evals_module
    spec.loader.exec_module(evals_module)

    rows = [
        {"model": "mock-strong", "cache_hit": True},
        {"model": "mock-small", "cache_hit": True},
        {"model": "mock-strong", "cache_hit": False},
        {"model": "mock-small", "cache_hit": False},
    ]

    class FakeResponse:
        status_code = 200

        def __init__(self, row):
            self._row = row

        def json(self):
            return {
                "model": self._row["model"],
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "router": {
                    "cache_hit": self._row["cache_hit"],
                    "route": "cache" if self._row["cache_hit"] else "small",
                    "routing_ms": 1.0,
                    "estimated_cost_usd": 0.0 if self._row["cache_hit"] else 0.001,
                    "always_frontier_cost_usd": 0.002,
                },
            }

    class FakeClient:
        def __init__(self):
            self.index = 0

        def post(self, *args, **kwargs):
            row = rows[self.index]
            self.index += 1
            return FakeResponse(row)

    class FakeJudge:
        def score(self, *args, **kwargs):
            return 50.0

    prompts = [{"id": f"p{i}", "prompt": "hello", "domain": "general"} for i in range(len(rows))]
    _, summary = evals_module.run_strategy(
        "routed_cached", "Routed + cache", FakeClient(), prompts, "auto", "mock-strong", FakeJudge(),
        cache_bypass=False,
    )
    assert summary["cache_hits"] == 2
    assert summary["provider_calls"] == 2
    assert summary["strong_calls"] == 1
    assert summary["small_calls"] == 1


def test_semantic_guard_blocks_short_lowercase_swap_and_task_verb_swap() -> None:
    from router.cache import guard_compatible

    assert not guard_compatible(
        False,
        cache_guard("capital of france?"),
        cache_guard("capital of germany?"),
        None,
        None,
        0.70,
    )
    assert not guard_compatible(
        False,
        cache_guard("Compare Python and Java"),
        cache_guard("Explain Python and Java"),
        None,
        None,
        0.70,
    )
    assert guard_compatible(
        False,
        cache_guard("What is the difference between TCP and UDP?"),
        cache_guard("How do TCP and UDP compare?"),
        None,
        None,
        0.70,
    )


def test_case_only_prompt_hits_cache() -> None:
    cache = SemanticCache(threshold=0.86, ttl_seconds=60, max_entries=10, dim=64)
    original = "What is the capital of France?"
    repeat = "what is the capital of france?"
    assert cache_guard(original) == cache_guard(repeat)
    cache.put("auto", "{}", _embed(original), {"answer": "Paris"}, guard=cache_guard(original))
    hit = cache.lookup("auto", "{}", _embed(repeat), guard=cache_guard(repeat))
    assert hit is not None and hit.payload == {"answer": "Paris"}


def test_guard_and_difficulty_features_truncate_to_8000_chars() -> None:
    from router.features import difficulty_features

    base = "word " * 2000  # 10,000 characters, truncated at 8,000
    assert cache_guard(base + "france") == cache_guard(base + "germany")
    assert difficulty_features(base + "alpha") == difficulty_features(base + "beta")


def test_settings_validation_and_threshold_header_defaults() -> None:
    import pytest

    with pytest.raises(ValueError):
        Settings(max_request_bytes=-1)
    with pytest.raises(ValueError):
        Settings(onnx_intra_op_threads=0)
    assert Settings(max_request_bytes=0).max_request_bytes == 0
    assert Settings(admin_api_key="key").allow_threshold_header is None
    env = Settings.from_env({"ADMIN_API_KEY": "key", "ALLOW_THRESHOLD_HEADER": "true", "MAX_REQUEST_BYTES": "0"})
    assert env.allow_threshold_header is True and env.max_request_bytes == 0


def test_eval_parser_accepts_onnx_router_backend(monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location("run_evals_onnx_choice", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["run_evals.py", "--router-backend", "onnx"])
    args = module.parse_args()
    assert args.router_backend == "onnx"
