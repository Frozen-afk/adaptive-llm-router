#!/usr/bin/env python3
"""One-command evaluation of always-frontier vs routed vs routed+cached.

    python evals/run_evals.py

By default this starts the proxy in mock/offline mode on a free local port,
runs all prompts over real HTTP, judges answers with the offline proxy scorer,
writes evals/results.json and evals/results.md, and prints the markdown table.

To evaluate a running server backed by real models:
    python evals/run_evals.py --base-url http://127.0.0.1:8000
Set JUDGE_MODEL / JUDGE_BASE_URL / JUDGE_API_KEY (or OPENAI_*) to use an LLM
judge instead of the offline scorer.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = Path(__file__).resolve().parent
for entry in (ROOT, EVALS_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from judge import Judge  # noqa: E402
from router.stats import percentile  # noqa: E402

PROMPTS_PATH = EVALS_DIR / "prompts.jsonl"
DEFAULT_OUT_PREFIX = EVALS_DIR / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=PROMPTS_PATH)
    parser.add_argument("--base-url", default="", help="Evaluate an already running proxy instead of spawning a mock server")
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX, help="Writes <prefix>.json and <prefix>.md")
    parser.add_argument("--router-backend", choices=("baseline", "transformer", "onnx", "auto"), default="baseline")
    parser.add_argument("--router-threshold", type=float, default=None, help="Optional override; default uses the artifact's validation-tuned threshold")
    parser.add_argument("--cache-threshold", type=float, default=0.86)
    parser.add_argument("--cache-ttl-seconds", type=float, default=3600.0)
    parser.add_argument("--cache-max-entries", type=int, default=512)
    parser.add_argument("--cache-embedding-dim", type=int, default=512)
    parser.add_argument("--cache-embedder", choices=("hash", "onnx"), default="hash")
    parser.add_argument("--cache-onnx-model-dir", type=Path, default=None, help="Local ONNX sentence-embedding model for --cache-embedder onnx")
    parser.add_argument("--pareto-curve", choices=("auto", "on", "off"), default="auto", help="Threshold sweep 0.1-0.9; auto runs it only for a spawned mock server")
    parser.add_argument("--small-latency-ms", type=float, default=60.0, help="Mock provider simulated latency (spawned server only)")
    parser.add_argument("--strong-latency-ms", type=float, default=240.0, help="Mock provider simulated latency (spawned server only)")
    parser.add_argument("--judge-mode", choices=("auto", "offline", "llm"), default="auto")
    parser.add_argument("--limit", type=int, default=0, help="Limit prompt count for a smoke run (0 = all)")
    parser.add_argument("--no-warmup", action="store_true")
    return parser.parse_args()


@dataclass
class ServerHandle:
    base_url: str
    process: subprocess.Popen | None = None
    tempdir: tempfile.TemporaryDirectory | None = None
    log_path: Path | None = None

    def close(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        if self.tempdir is not None:
            self.tempdir.cleanup()

    def log_tail(self, lines: int = 30) -> str:
        if self.log_path is None or not self.log_path.exists():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_mock_server(args: argparse.Namespace, latency_override_ms: float | None = None) -> ServerHandle:
    port = _free_port()
    tempdir = tempfile.TemporaryDirectory(prefix="llm_router_eval_")
    env = os.environ.copy()
    small_latency = args.small_latency_ms if latency_override_ms is None else latency_override_ms
    strong_latency = args.strong_latency_ms if latency_override_ms is None else latency_override_ms
    env.update(
        {
            "PROVIDER": "mock",
            "SMALL_MODEL": "mock-small",
            "STRONG_MODEL": "mock-strong",
            "AUTO_MODEL": "auto",
            "OPENAI_API_KEY": "",
            "SMALL_API_KEY": "",
            "STRONG_API_KEY": "",
            "SMALL_BASE_URL": "",
            "STRONG_BASE_URL": "",
            "ROUTER_BACKEND": args.router_backend,
            "ROUTER_BASELINE_PATH": str(ROOT / "models" / "router_baseline.json"),
            "ROUTER_MODEL_DIR": str(ROOT / "artifacts" / "router_deberta"),
            "CACHE_ENABLED": "true",
            "CACHE_THRESHOLD": str(args.cache_threshold),
            "CACHE_TTL_SECONDS": str(args.cache_ttl_seconds),
            "CACHE_MAX_ENTRIES": str(args.cache_max_entries),
            "CACHE_EMBEDDING_DIM": str(args.cache_embedding_dim),
            "CACHE_EMBEDDER": args.cache_embedder,
            "CACHE_BACKEND": "memory",
            "ADMIN_API_KEY": "",
            "TIER_FALLBACK_ENABLED": "false",
            "MOCK_SMALL_LATENCY_MS": str(small_latency),
            "MOCK_STRONG_LATENCY_MS": str(strong_latency),
            "PRICING_PATH": str(ROOT / "config" / "prices.json"),
            "DB_PATH": os.path.join(tempdir.name, "eval.sqlite"),
            "STATIC_DIR": str(ROOT / "router" / "static"),
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "LOG_LEVEL": "warning",
            "PYTHONPATH": str(ROOT),
        }
    )
    if args.router_threshold is None:
        env.pop("ROUTER_THRESHOLD", None)
    else:
        env["ROUTER_THRESHOLD"] = str(args.router_threshold)
    if args.cache_embedder == "onnx":
        model_dir = args.cache_onnx_model_dir or (ROOT / "artifacts" / "cache_onnx")
        env["CACHE_ONNX_MODEL_DIR"] = str(Path(model_dir).resolve())
    else:
        env.pop("CACHE_ONNX_MODEL_DIR", None)
    log_path = Path(tempdir.name) / "server.log"
    with open(log_path, "wb") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-m", "router"],
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    base_url = f"http://127.0.0.1:{port}"
    handle = ServerHandle(base_url=base_url, process=process, tempdir=tempdir, log_path=log_path)
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if process.poll() is not None:
            tail = handle.log_tail()
            handle.close()
            raise RuntimeError(f"Proxy server exited early (code {process.returncode}):\n{tail}")
        try:
            response = httpx.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200:
                return handle
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    tail = handle.log_tail()
    handle.close()
    raise RuntimeError(f"Proxy server did not become healthy in time:\n{tail}")


def load_prompts(path: Path, limit: int = 0) -> list[dict]:
    prompts: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                prompts.append(json.loads(line))
    if limit and limit > 0:
        prompts = prompts[:limit]
    return prompts


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_strategy(
    name: str,
    label: str,
    client: httpx.Client,
    prompts: list[dict],
    auto_model: str,
    strong_model: str,
    judge: Judge,
    cache_bypass: bool,
    router_threshold: float | None = None,
    progress: bool = True,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for index, item in enumerate(prompts, start=1):
        body = {
            "model": strong_model if name == "always_frontier" else auto_model,
            "messages": item.get("messages") or [{"role": "user", "content": item["prompt"]}],
            "temperature": 0,
            "max_tokens": 512,
        }
        headers: dict[str, str] = {}
        if cache_bypass:
            headers["x-router-cache"] = "off"
        if router_threshold is not None:
            headers["x-router-threshold"] = f"{float(router_threshold):.2f}"
        start = time.perf_counter()
        response = client.post("/v1/chat/completions", json=body, headers=headers)
        latency_ms = (time.perf_counter() - start) * 1000.0
        if response.status_code != 200:
            raise RuntimeError(f"{label}: prompt {item['id']} failed with HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        meta = payload.get("router", {})
        answer = payload["choices"][0]["message"]["content"]
        quality = judge.score(item["prompt"], answer, item.get("reference", ""), item.get("key_points", []))
        rows.append(
            {
                "id": item["id"],
                "domain": item.get("domain", "unknown"),
                "cache_group": item.get("cache_group"),
                "pair_type": item.get("pair_type"),
                "cache_expectation": item.get("cache_expectation"),
                "negative_kind": item.get("negative_kind"),
                "cache_hit": bool(meta.get("cache_hit", False)),
                "route": meta.get("route"),
                "model": payload.get("model"),
                "latency_ms": latency_ms,
                "routing_ms": float(meta.get("routing_ms") or 0.0),
                "routing_eligible": meta.get("route") != "passthrough",
                "prompt_tokens": int(payload["usage"]["prompt_tokens"]),
                "completion_tokens": int(payload["usage"]["completion_tokens"]),
                "cost_usd": float(meta.get("estimated_cost_usd") or 0.0),
                "always_frontier_cost_usd": float(meta.get("always_frontier_cost_usd") or 0.0),
                "quality": float(quality),
            }
        )
        if progress and (index % 40 == 0 or index == len(prompts)):
            print(f"[eval] {label}: {index}/{len(prompts)} prompts", flush=True)

    latencies = [row["latency_ms"] for row in rows]
    routing_latencies = [row["routing_ms"] for row in rows if row["routing_eligible"]]
    cache_hits = sum(1 for row in rows if row["cache_hit"])
    # A cache hit returns the original payload's model name but never calls a
    # provider. Count provider calls only for rows that missed the cache.
    provider_rows = [row for row in rows if not row["cache_hit"]]
    strong_calls = sum(1 for row in provider_rows if row["model"] == strong_model)
    small_calls = sum(1 for row in provider_rows if row["model"] != strong_model)
    summary = {
        "label": label,
        "requests": len(rows),
        "quality_mean": round(_mean([row["quality"] for row in rows]), 2),
        "latency_p50_ms": round(percentile(latencies, 0.50) or 0.0, 2),
        "latency_p95_ms": round(percentile(latencies, 0.95) or 0.0, 2),
        "latency_mean_ms": round(_mean(latencies), 2),
        "routing_p50_ms": round(percentile(routing_latencies, 0.50), 3) if routing_latencies else None,
        "routing_p95_ms": round(percentile(routing_latencies, 0.95), 3) if routing_latencies else None,
        "routing_mean_ms": round(_mean(routing_latencies), 3) if routing_latencies else None,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / len(rows), 4) if rows else 0.0,
        "provider_calls": len(provider_rows),
        "strong_calls": strong_calls,
        "small_calls": small_calls,
        "strong_call_rate": round(strong_calls / len(rows), 4) if rows else 0.0,
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "completion_tokens": sum(row["completion_tokens"] for row in rows),
        "total_cost_usd": round(sum(row["cost_usd"] for row in rows), 8),
        "quality_min": min((row["quality"] for row in rows), default=0.0),
        "quality_max": max((row["quality"] for row in rows), default=0.0),
    }
    return rows, summary


def cache_safety_metrics(rows: list[dict]) -> dict:
    """Measure expected-hit rate and false-hit rate from one cached run."""

    def probe_stats(pair_type: str) -> dict:
        selected = [row for row in rows if row.get("pair_type") == pair_type]
        hits = sum(1 for row in selected if row.get("cache_hit"))
        attempts = len(selected)
        return {
            "attempts": attempts,
            "hits": hits,
            "rate": round(hits / attempts, 4) if attempts else 0.0,
        }

    near = probe_stats("near_duplicate")
    semantic = probe_stats("semantic_paraphrase")
    hard = probe_stats("hard_negative")
    hard_by_kind: dict[str, dict] = {}
    for row in rows:
        if row.get("pair_type") != "hard_negative":
            continue
        kind = row.get("negative_kind") or "unknown"
        entry = hard_by_kind.setdefault(kind, {"attempts": 0, "false_hits": 0})
        entry["attempts"] += 1
        if row.get("cache_hit"):
            entry["false_hits"] += 1
    for entry in hard_by_kind.values():
        entry["false_hit_rate"] = round(entry["false_hits"] / entry["attempts"], 4) if entry["attempts"] else 0.0
    expected_attempts = near["attempts"] + semantic["attempts"]
    expected_hits = near["hits"] + semantic["hits"]
    base_rows = [row for row in rows if row.get("pair_type") == "base"]
    return {
        "near_duplicate": near,
        "semantic_paraphrase": semantic,
        "hard_negative": {
            "attempts": hard["attempts"],
            "false_hits": hard["hits"],
            "false_hit_rate": hard["rate"],
            "by_kind": hard_by_kind,
        },
        "expected_hit_attempts": expected_attempts,
        "expected_hits": expected_hits,
        "expected_hit_rate": round(expected_hits / expected_attempts, 4) if expected_attempts else 0.0,
        "base_requests": len(base_rows),
        "base_hits": sum(1 for row in base_rows if row.get("cache_hit")),
    }


def markdown_table(summary: dict, quality_label: str = "") -> str:
    baseline = summary["always_frontier"]["total_cost_usd"]
    rows = [
        "| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | False-hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("always_frontier", "Always frontier"), ("routed", "Routed"), ("routed_cached", "Routed + cache")):
        item = summary[key]
        routing = (
            f"{item['routing_p50_ms']:.3f} / {item['routing_p95_ms']:.3f}"
            if item["routing_p50_ms"] is not None
            else "n/a"
        )
        false_cell = "n/a"
        if key == "always_frontier":
            cache_cell = "n/a"
            vs_cell = "baseline"
        else:
            cache_cell = f"{item['cache_hit_rate'] * 100:.1f}% ({item['cache_hits']}/{item['requests']})"
            saved = baseline - item["total_cost_usd"]
            saved_pct = (saved / baseline * 100.0) if baseline > 0 else 0.0
            vs_cell = f"saves ${saved:.6f} ({saved_pct:.1f}%)"
        if key == "routed_cached" and item.get("cache_safety"):
            safety = item["cache_safety"]["hard_negative"]
            false_cell = f"{safety['false_hit_rate'] * 100:.1f}% ({safety['false_hits']}/{safety['attempts']})"
        rows.append(
            f"| {label} | {item['quality_mean']:.1f} | {item['latency_p50_ms']:.2f} | {item['latency_p95_ms']:.2f} | "
            f"{routing} | {cache_cell} | {false_cell} | "
            f"{item['strong_calls']}/{item['requests']} ({item['strong_call_rate'] * 100:.1f}%) | "
            f"${item['total_cost_usd']:.6f} | {vs_cell} |"
        )
    return "\n".join(rows)


def pareto_efficient_flags(points: list[dict]) -> list[bool]:
    """Mark points not dominated on (lower cost, higher quality)."""
    flags: list[bool] = []
    for index, point in enumerate(points):
        dominated = False
        for other_index, other in enumerate(points):
            if other_index == index:
                continue
            no_worse = (
                other["total_cost_usd"] <= point["total_cost_usd"]
                and other["quality_mean"] >= point["quality_mean"]
            )
            strictly_better = (
                other["total_cost_usd"] < point["total_cost_usd"]
                or other["quality_mean"] > point["quality_mean"]
            )
            # Collapse identical (cost, quality) points to the first threshold.
            duplicate = (
                other["total_cost_usd"] == point["total_cost_usd"]
                and other["quality_mean"] == point["quality_mean"]
                and other_index < index
            )
            if no_worse and (strictly_better or duplicate):
                dominated = True
                break
        flags.append(not dominated)
    return flags


def run_pareto_curve(
    args: argparse.Namespace,
    prompts: list[dict],
    judge: Judge,
    base_url: str | None = None,
) -> dict:
    """Sweep router thresholds 0.1..0.9 for Routed and Routed + cache.

    For a spawned mock server the curve uses zero simulated provider delay:
    quality, token counts, cost and cache behaviour do not depend on the sleep
    used to make latency realistic. An external server keeps its own latency.
    """
    thresholds = [round(0.1 * step, 1) for step in range(1, 10)]
    strategies = (("routed", True), ("routed_cached", False))
    curve: dict = {
        "thresholds": thresholds,
        "provider_delay_ms": None if base_url else 0.0,
        "note": (
            "External server: its configured provider latency applies."
            if base_url
            else "Spawned mock server with simulated provider delay set to 0 ms; quality, tokens, cost and cache behaviour are unchanged."
        ),
        "strategies": {"routed": [], "routed_cached": []},
    }
    handle: ServerHandle | None = None
    # An external server may have ADMIN_API_KEY set; a spawned mock never does.
    admin_key = (os.environ.get("ADMIN_API_KEY") or "").strip() if base_url is not None else ""
    client_headers = {"x-admin-key": admin_key} if admin_key else {}
    try:
        if base_url is None:
            curve_args = copy.copy(args)
            curve_args.small_latency_ms = 0.0
            curve_args.strong_latency_ms = 0.0
            handle = start_mock_server(curve_args, latency_override_ms=0.0)
            base_url = handle.base_url
        with httpx.Client(base_url=base_url.rstrip("/"), timeout=180.0, headers=client_headers) as client:
            health_response = client.get("/health")
            health_response.raise_for_status()
            models = health_response.json()["models"]
            for threshold in thresholds:
                for name, cache_bypass in strategies:
                    client.post("/admin/cache/clear").raise_for_status()
                    rows, item_summary = run_strategy(
                        name,
                        f"{name} @ {threshold:.1f}",
                        client,
                        prompts,
                        models["auto"],
                        models["strong"],
                        judge,
                        cache_bypass=cache_bypass,
                        router_threshold=threshold,
                        progress=False,
                    )
                    point = {
                        "threshold": threshold,
                        "quality_mean": item_summary["quality_mean"],
                        "total_cost_usd": item_summary["total_cost_usd"],
                        "strong_calls": item_summary["strong_calls"],
                        "small_calls": item_summary["small_calls"],
                        "provider_calls": item_summary["provider_calls"],
                        "strong_call_rate": item_summary["strong_call_rate"],
                        "cache_hits": item_summary["cache_hits"],
                        "cache_hit_rate": item_summary["cache_hit_rate"],
                        "requests": item_summary["requests"],
                    }
                    if name == "routed_cached":
                        safety = cache_safety_metrics(rows)
                        point["cache_safety"] = safety
                        point["false_hit_rate"] = safety["hard_negative"]["false_hit_rate"]
                    curve["strategies"][name].append(point)
        for name in curve["strategies"]:
            flags = pareto_efficient_flags(curve["strategies"][name])
            for point, flag in zip(curve["strategies"][name], flags):
                point["pareto_efficient"] = flag
    finally:
        if handle is not None:
            handle.close()
    return curve


def build_report(
    summary: dict,
    table: str,
    judge: Judge,
    health: dict,
    stats: dict,
    prompts: list[dict],
    args: argparse.Namespace,
    generated_utc: str,
    pareto_curve: dict | None = None,
) -> str:
    pair_types = Counter(item.get("pair_type") for item in prompts)
    near_duplicate_requests = pair_types.get("near_duplicate", 0)
    semantic_paraphrase_requests = pair_types.get("semantic_paraphrase", 0)
    hard_negative_requests = pair_types.get("hard_negative", 0)
    repeat_requests = near_duplicate_requests + semantic_paraphrase_requests
    base_prompts = len(prompts) - repeat_requests - hard_negative_requests
    groups = sorted({item.get("cache_group") for item in prompts if item.get("cache_group")})
    repeat_share = (repeat_requests / len(prompts) * 100.0) if prompts else 0.0
    quality_mode = (
        "offline proxy scorer (not a correctness measure)"
        if judge.mode == "offline"
        else f"LLM judge `{judge.model}`"
    )
    provider = "mock/offline" if health.get("offline") else "real provider"
    router_info = stats.get("router", {})
    pricing = stats.get("pricing", {})
    cache_embedder = stats.get("cache_embedder", {})
    price_bits = ", ".join(
        f"{model}: ${entry['input_per_million']:.2f}/${entry['output_per_million']:.2f} per 1M in/out"
        for model, entry in pricing.items()
    )
    lines = [
        "# Evaluation results",
        "",
        f"Generated: {generated_utc}",
        "",
        "## Summary",
        "",
        table,
        "",
        "## Run configuration",
        "",
        f"- Prompts: {len(prompts)} requests: {base_prompts} base prompts + {near_duplicate_requests} near-duplicate rewrites + "
        f"{semantic_paraphrase_requests} true semantic paraphrases + {hard_negative_requests} hard-negative probes across "
        f"{len(groups)} cache groups ({repeat_share:.1f}% repeat requests; hard negatives are expected misses).",
        f"- Quality scorer: {quality_mode}.",
        f"- Provider: {provider}. Health: `models={health.get('models')}`, latency settings on mock = "
        f"{stats.get('provider', {}).get('simulated_latency_ms', 'not applicable')} ms.",
        f"- Router: `{router_info.get('backend')}`, threshold {router_info.get('threshold')}, "
        f"small model `{health.get('models', {}).get('small')}`, strong model `{health.get('models', {}).get('strong')}`.",
        f"- Cache: `{cache_embedder.get('name', args.cache_embedder)}` embedder ({cache_embedder.get('dim', 'n/a')} dims), "
        f"threshold {args.cache_threshold}, TTL {args.cache_ttl_seconds:.0f}s, capacity {args.cache_max_entries}. "
        "Bypassed for Routed; cleared before Routed + cache.",
        f"- Estimated prices: {price_bits or 'no price entries'}.",
        "",
    ]
    safety = summary.get("routed_cached", {}).get("cache_safety")
    if safety:
        lines += [
            "## Cache hit rate and false-hit rate",
            "",
            "| Probe type | Expected | Attempts | Hits | Rate |",
            "|---|---|---:|---:|---:|",
            f"| Near-duplicate rewrites | hit | {safety['near_duplicate']['attempts']} | {safety['near_duplicate']['hits']} | "
            f"{safety['near_duplicate']['rate'] * 100:.1f}% |",
            f"| True semantic paraphrases | hit | {safety['semantic_paraphrase']['attempts']} | {safety['semantic_paraphrase']['hits']} | "
            f"{safety['semantic_paraphrase']['rate'] * 100:.1f}% |",
            f"| Hard negatives | miss | {safety['hard_negative']['attempts']} | {safety['hard_negative']['false_hits']} false hits | "
            f"{safety['hard_negative']['false_hit_rate'] * 100:.1f}% false-hit rate |",
            "",
            f"Expected-hit probes: {safety['expected_hits']}/{safety['expected_hit_attempts']} "
            f"({safety['expected_hit_rate'] * 100:.1f}%). Base requests that hit an existing entry: "
            f"{safety['base_hits']}/{safety['base_requests']}.",
            "",
        ]
        kinds = safety["hard_negative"].get("by_kind", {})
        if kinds:
            lines.append(
                "Hard negatives by kind (false hits / attempts): "
                + ", ".join(
                    f"{kind} {entry['false_hits']}/{entry['attempts']}" for kind, entry in sorted(kinds.items())
                )
                + "."
            )
            lines.append("")
    if pareto_curve:
        routed_by = {point["threshold"]: point for point in pareto_curve["strategies"]["routed"]}
        cached_by = {point["threshold"]: point for point in pareto_curve["strategies"]["routed_cached"]}
        lines += [
            "## Cost-quality Pareto curve",
            "",
            "Router threshold sweep from 0.1 to 0.9. `*` marks a Pareto-efficient point for that strategy "
            "(no other measured threshold has both lower or equal cost and higher or equal quality).",
            "",
            pareto_curve.get("note", ""),
            "",
            "| Threshold | Routed quality | Routed cost (USD) | Routed strong calls | Routed + cache quality | Routed + cache cost (USD) | Routed + cache strong calls | Routed + cache hit rate | Routed + cache false-hit rate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for threshold in pareto_curve["thresholds"]:
            routed = routed_by[threshold]
            cached = cached_by[threshold]
            routed_mark = "*" if routed.get("pareto_efficient") else ""
            cached_mark = "*" if cached.get("pareto_efficient") else ""
            lines.append(
                f"| {threshold:.1f} | {routed['quality_mean']:.1f}{routed_mark} | ${routed['total_cost_usd']:.6f} | "
                f"{routed['strong_calls']}/{routed['requests']} ({routed['strong_call_rate'] * 100:.1f}%) | "
                f"{cached['quality_mean']:.1f}{cached_mark} | ${cached['total_cost_usd']:.6f} | "
                f"{cached['strong_calls']}/{cached['requests']} ({cached['strong_call_rate'] * 100:.1f}%) | "
                f"{cached['cache_hit_rate'] * 100:.1f}% | {cached.get('false_hit_rate', 0.0) * 100:.1f}% |"
            )
        lines.append("")
    lines += [
        "## Reading these numbers",
        "",
        "- Quality is the mean answer score over all prompts, judged by the same scorer for every strategy. "
        "With the offline proxy, the score rewards reference overlap, structure and relevance, not factual truth.",
        f"- The prompt mix contains {near_duplicate_requests} near-duplicate rewrites, {semantic_paraphrase_requests} true semantic "
        f"paraphrases and {hard_negative_requests} hard-negative probes ({repeat_share:.1f}% expected-hit repeats). "
        "A workload with fewer repeats gets fewer hits.",
        "- Near-duplicate rewrites share almost all words and should hit. True semantic paraphrases use different words: "
        "the default hashed lexical embedder can miss them while an optional ONNX sentence embedder may match them. "
        "Hard negatives differ by an entity, object, verb, number, negation, system prompt or earlier turn and must not hit.",
        "- Mock provider latency is simulated by configuration (`MOCK_SMALL_LATENCY_MS`, `MOCK_STRONG_LATENCY_MS`). "
        "Latency includes the full local HTTP round trip. Real provider latency will differ.",
        "- Cost is estimated from token counts and configured prices, not from a provider invoice.",
        "- The `Routed` run uses header `x-router-cache: off`; the `Routed + cache` run starts with an empty cache.",
        "- Strong-model calls count provider calls only; cache hits are excluded even when the cached answer came from the strong model.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts, args.limit)
    if not prompts:
        raise SystemExit("No prompts loaded.")
    judge = Judge.from_env(args.judge_mode)
    handle: ServerHandle | None = None
    generated_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        if args.base_url:
            base_url = args.base_url.rstrip("/")
        else:
            handle = start_mock_server(args)
            base_url = handle.base_url
            print(f"[eval] started mock proxy at {base_url} (router={args.router_backend})", flush=True)
        # An external server may have ADMIN_API_KEY set; a spawned mock never does.
        admin_key = (os.environ.get("ADMIN_API_KEY") or "").strip() if handle is None else ""
        client_headers = {"x-admin-key": admin_key} if admin_key else {}
        with httpx.Client(base_url=base_url, timeout=180.0, headers=client_headers) as client:
            health_response = None
            for attempt in range(20):
                try:
                    health_response = client.get("/health")
                    if health_response.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if handle is not None and handle.process is not None and handle.process.poll() is not None:
                    break
                time.sleep(0.5)
            if health_response is None or health_response.status_code != 200:
                logger = handle.log_tail() if handle is not None else ""
                raise RuntimeError(f"Could not reach /health at {base_url}. {logger}")
            health = health_response.json()
            models = health["models"]
            auto_model, strong_model, small_model = models["auto"], models["strong"], models["small"]
            print(
                f"[eval] health: provider={health['provider']} offline={health['offline']} "
                f"router={health['router_backend']} judge={judge.mode}",
                flush=True,
            )

            if not args.no_warmup:
                warmup_requests = [
                    (
                        {"x-router-cache": "off"},
                        {"model": auto_model, "messages": [{"role": "user", "content": "Warm up the routing path."}], "temperature": 0},
                    ),
                    (
                        {},
                        {"model": strong_model, "messages": [{"role": "user", "content": "Warm up the frontier path."}], "temperature": 0},
                    ),
                ]
                for headers, body in warmup_requests:
                    warm = client.post("/v1/chat/completions", json=body, headers=headers)
                    warm.raise_for_status()

            summary: dict[str, dict] = {}
            item_meta_keys = ("pair_type", "cache_expectation", "negative_kind")
            per_prompt: dict[str, dict] = {
                item["id"]: {
                    "id": item["id"],
                    "domain": item.get("domain"),
                    "cache_group": item.get("cache_group"),
                    **{key: item.get(key) for key in item_meta_keys},
                    "strategies": {},
                }
                for item in prompts
            }

            strategies = (
                ("always_frontier", "Always frontier", False, False),
                ("routed", "Routed", True, False),
                ("routed_cached", "Routed + cache", False, True),
            )
            for name, label, cache_bypass, clear_cache in strategies:
                client.post("/admin/cache/clear").raise_for_status()
                print(f"[eval] running {label} on {len(prompts)} prompts...", flush=True)
                rows, item_summary = run_strategy(
                    name, label, client, prompts, auto_model, strong_model, judge, cache_bypass=cache_bypass
                )
                if name == "routed_cached":
                    item_summary["cache_safety"] = cache_safety_metrics(rows)
                summary[name] = item_summary
                for row in rows:
                    trimmed = {
                        key: value
                        for key, value in row.items()
                        if key not in ("id", "domain", "cache_group") + item_meta_keys
                    }
                    per_prompt[row["id"]]["strategies"][name] = trimmed

            baseline_cost = summary["always_frontier"]["total_cost_usd"]
            for item in summary.values():
                saved = baseline_cost - item["total_cost_usd"]
                item["cost_saved_vs_always_frontier_usd"] = round(saved, 8)
                item["cost_saved_pct"] = round((saved / baseline_cost * 100.0) if baseline_cost > 0 else 0.0, 2)

            stats = client.get("/stats").json()
            want_curve = args.pareto_curve == "on" or (args.pareto_curve == "auto" and not args.base_url)
            pareto_curve = None
            if want_curve:
                print("[eval] running Pareto threshold sweep 0.1-0.9 (Routed and Routed + cache)...", flush=True)
                pareto_curve = run_pareto_curve(
                    args, prompts, judge, base_url=(base_url if args.base_url else None)
                )
            quality_label = "offline proxy" if judge.mode == "offline" else f"LLM judge {judge.model}"
            table = markdown_table(summary, quality_label)
            report = build_report(
                summary, table, judge, health, stats, prompts, args, generated_utc, pareto_curve=pareto_curve
            )
            pair_types = Counter(item.get("pair_type") for item in prompts)
            near_duplicate_requests = pair_types.get("near_duplicate", 0)
            semantic_paraphrase_requests = pair_types.get("semantic_paraphrase", 0)
            hard_negative_requests = pair_types.get("hard_negative", 0)
            document = {
                "generated_utc": generated_utc,
                "evaluation": {
                    "prompts": len(prompts),
                    "base_prompts": len(prompts) - near_duplicate_requests - semantic_paraphrase_requests - hard_negative_requests,
                    "near_duplicate_requests": near_duplicate_requests,
                    "semantic_paraphrase_requests": semantic_paraphrase_requests,
                    "hard_negative_requests": hard_negative_requests,
                    "pair_type_counts": dict(pair_types),
                    "cache_groups": sorted({item.get("cache_group") for item in prompts if item.get("cache_group")}),
                    "cache_embedder": stats.get("cache_embedder", {}),
                    "judge": judge.describe(),
                    "server": {"base_url": base_url, "health": health, "spawned_mock": handle is not None},
                    "request": {"temperature": 0, "max_tokens": 512},
                    "spawned_router_backend": args.router_backend if handle is not None else None,
                    "pricing": stats.get("pricing", {}),
                    "router": stats.get("router", {}),
                    "provider": stats.get("provider", {}),
                },
                "summary": summary,
                "pareto_curve": pareto_curve,
                "per_prompt": list(per_prompt.values()),
            }
            args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
            json_path = args.out_prefix.with_suffix(".json")
            md_path = args.out_prefix.with_suffix(".md")
            json_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
            md_path.write_text(report + "\n", encoding="utf-8")
            print("", flush=True)
            print(table, flush=True)
            print("", flush=True)
            print(f"[done] wrote {json_path} and {md_path}", flush=True)
    finally:
        judge.close()
        if handle is not None:
            handle.close()


if __name__ == "__main__":
    main()
