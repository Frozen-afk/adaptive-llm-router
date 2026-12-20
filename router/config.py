"""Environment-driven settings. No third-party settings library is needed."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(env: dict[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    return default if raw is None or raw == "" else int(raw)


def _float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    return default if raw is None or raw == "" else float(raw)


def _optional_float(env: dict[str, str], name: str) -> float | None:
    raw = env.get(name)
    return None if raw is None or raw.strip() == "" else float(raw)


def _optional_int(env: dict[str, str], name: str) -> int | None:
    raw = env.get(name)
    return None if raw is None or raw.strip() == "" else int(raw)


def _optional_bool(env: dict[str, str], name: str) -> bool | None:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return None
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _path(env: dict[str, str], name: str, default: Path) -> Path:
    raw = env.get(name)
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class Settings:
    # Provider
    provider: str = "mock"
    auto_model: str = "auto"
    small_model: str = "mock-small"
    strong_model: str = "mock-strong"

    # OpenAI-compatible upstream (used when provider == "openai")
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    small_base_url: str = ""
    small_api_key: str = ""
    strong_base_url: str = ""
    strong_api_key: str = ""

    # Router
    router_backend: str = "auto"  # auto | baseline | transformer
    router_model_dir: Path = ROOT / "artifacts" / "router_deberta"
    router_baseline_path: Path = ROOT / "models" / "router_baseline.json"
    router_threshold: float | None = None  # None = use the artifact's validation-tuned threshold
    router_max_length: int | None = None  # None = use the artifact's trained max_length

    # Semantic cache
    cache_enabled: bool = True
    cache_threshold: float = 0.86
    cache_ttl_seconds: float = 3600.0
    cache_max_entries: int = 512
    cache_embedding_dim: int = 512
    cache_embedder: str = "hash"  # hash | onnx (optional local sentence model)
    cache_onnx_model_dir: Path = ROOT / "artifacts" / "cache_onnx"
    cache_onnx_max_length: int = 256
    cache_backend: str = "memory"  # memory | redis
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "llm_router:cache"

    # Production limits and upstream resilience
    admin_api_key: str = ""
    allow_threshold_header: bool | None = None  # None = off when ADMIN_API_KEY is set
    max_request_bytes: int = 1_048_576  # 0 disables the limit
    upstream_max_retries: int = 2
    upstream_retry_base_delay: float = 0.25
    upstream_retry_max_delay: float = 2.0
    tier_fallback_enabled: bool = False
    stream_include_usage: bool = True
    onnx_intra_op_threads: int = 1

    # Cost model (USD per million tokens, keyed by model name)
    pricing_path: Path = ROOT / "config" / "prices.json"

    # Mock provider
    mock_small_latency_ms: float = 60.0
    mock_strong_latency_ms: float = 240.0

    # Storage and static files
    db_path: Path = ROOT / "data" / "router.db"
    static_dir: Path = ROOT / "router" / "static"
    cors_origins: str = "*"

    def __post_init__(self) -> None:
        if self.max_request_bytes < 0:
            raise ValueError("MAX_REQUEST_BYTES must be 0 or greater (0 disables the limit)")
        if self.onnx_intra_op_threads < 1:
            raise ValueError("ONNX_INTRA_OP_THREADS must be at least 1")

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)
        base = cls()
        return replace(
            base,
            provider=env.get("PROVIDER", base.provider).strip().lower(),
            auto_model=env.get("AUTO_MODEL", base.auto_model),
            small_model=env.get("SMALL_MODEL", base.small_model),
            strong_model=env.get("STRONG_MODEL", base.strong_model),
            openai_base_url=env.get("OPENAI_BASE_URL", base.openai_base_url).rstrip("/"),
            openai_api_key=env.get("OPENAI_API_KEY", ""),
            small_base_url=env.get("SMALL_BASE_URL", "").rstrip("/"),
            small_api_key=env.get("SMALL_API_KEY", ""),
            strong_base_url=env.get("STRONG_BASE_URL", "").rstrip("/"),
            strong_api_key=env.get("STRONG_API_KEY", ""),
            router_backend=env.get("ROUTER_BACKEND", base.router_backend).strip().lower(),
            router_model_dir=_path(env, "ROUTER_MODEL_DIR", base.router_model_dir),
            router_baseline_path=_path(env, "ROUTER_BASELINE_PATH", base.router_baseline_path),
            router_threshold=_optional_float(env, "ROUTER_THRESHOLD"),
            router_max_length=_optional_int(env, "ROUTER_MAX_LENGTH"),
            cache_enabled=_bool(env.get("CACHE_ENABLED"), base.cache_enabled),
            cache_threshold=_float(env, "CACHE_THRESHOLD", base.cache_threshold),
            cache_ttl_seconds=_float(env, "CACHE_TTL_SECONDS", base.cache_ttl_seconds),
            cache_max_entries=_int(env, "CACHE_MAX_ENTRIES", base.cache_max_entries),
            cache_embedding_dim=_int(env, "CACHE_EMBEDDING_DIM", base.cache_embedding_dim),
            cache_embedder=env.get("CACHE_EMBEDDER", base.cache_embedder).strip().lower(),
            cache_onnx_model_dir=_path(env, "CACHE_ONNX_MODEL_DIR", base.cache_onnx_model_dir),
            cache_onnx_max_length=_int(env, "CACHE_ONNX_MAX_LENGTH", base.cache_onnx_max_length),
            cache_backend=env.get("CACHE_BACKEND", base.cache_backend).strip().lower(),
            redis_url=env.get("REDIS_URL", base.redis_url),
            redis_key_prefix=env.get("REDIS_KEY_PREFIX", base.redis_key_prefix),
            admin_api_key=env.get("ADMIN_API_KEY", ""),
            allow_threshold_header=_optional_bool(env, "ALLOW_THRESHOLD_HEADER"),
            max_request_bytes=_int(env, "MAX_REQUEST_BYTES", base.max_request_bytes),
            upstream_max_retries=_int(env, "UPSTREAM_MAX_RETRIES", base.upstream_max_retries),
            upstream_retry_base_delay=_float(env, "UPSTREAM_RETRY_BASE_DELAY", base.upstream_retry_base_delay),
            upstream_retry_max_delay=_float(env, "UPSTREAM_RETRY_MAX_DELAY", base.upstream_retry_max_delay),
            tier_fallback_enabled=_bool(env.get("TIER_FALLBACK_ENABLED"), base.tier_fallback_enabled),
            stream_include_usage=_bool(env.get("STREAM_INCLUDE_USAGE"), base.stream_include_usage),
            onnx_intra_op_threads=_int(env, "ONNX_INTRA_OP_THREADS", base.onnx_intra_op_threads),
            pricing_path=_path(env, "PRICING_PATH", base.pricing_path),
            mock_small_latency_ms=_float(env, "MOCK_SMALL_LATENCY_MS", base.mock_small_latency_ms),
            mock_strong_latency_ms=_float(env, "MOCK_STRONG_LATENCY_MS", base.mock_strong_latency_ms),
            db_path=_path(env, "DB_PATH", base.db_path),
            static_dir=_path(env, "STATIC_DIR", base.static_dir),
            cors_origins=env.get("CORS_ORIGINS", base.cors_origins),
        )
