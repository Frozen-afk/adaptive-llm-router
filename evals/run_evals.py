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
    parser.add_argument("--router-backend", choices=("baseline", "transformer", "auto"), default="baseline")
    parser.add_argument("--router-threshold", type=float, default=None, help="Optional override; default uses the artifact's validation-tuned threshold")
    parser.add_argument("--cache-threshold", type=float, default=0.86)
    parser.add_argument("--cache-ttl-seconds", type=float, default=3600.0)
    parser.add_argument("--cache-max-entries", type=int, default=512)
    parser.add_argument("--cache-embedding-dim", type=int, default=512)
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


def start_mock_server(args: argparse.Namespace) -> ServerHandle:
    port = _free_port()
    tempdir = tempfile.TemporaryDirectory(prefix="llm_router_eval_")
    env = os.environ.copy()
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
            "MOCK_SMALL_LATENCY_MS": str(args.small_latency_ms),
            "MOCK_STRONG_LATENCY_MS": str(args.strong_latency_ms),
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
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for index, item in enumerate(prompts, start=1):
        body = {
            "model": strong_model if name == "always_frontier" else auto_model,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": 0,
            "max_tokens": 512,
        }
        headers = {"x-router-cache": "off"} if cache_bypass else {}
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
        if index % 40 == 0 or index == len(prompts):
            print(f"[eval] {label}: {index}/{len(prompts)} prompts", flush=True)

    latencies = [row["latency_ms"] for row in rows]
    routing_latencies = [row["routing_ms"] for row in rows if row["routing_eligible"]]
    cache_hits = sum(1 for row in rows if row["cache_hit"])
    strong_calls = sum(1 for row in rows if row["model"] == strong_model)
    small_calls = sum(1 for row in rows if row["model"] != strong_model)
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


def markdown_table(summary: dict, quality_label: str) -> str:
    baseline = summary["always_frontier"]["total_cost_usd"]
    rows = [
        "| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("always_frontier", "Always frontier"), ("routed", "Routed"), ("routed_cached", "Routed + cache")):
        item = summary[key]
        routing = (
            f"{item['routing_p50_ms']:.3f} / {item['routing_p95_ms']:.3f}"
            if item["routing_p50_ms"] is not None
            else "n/a"
        )
        if key == "always_frontier":
            cache_cell = "n/a"
            vs_cell = "baseline"
        else:
            cache_cell = f"{item['cache_hit_rate'] * 100:.1f}% ({item['cache_hits']}/{item['requests']})"
            saved = baseline - item["total_cost_usd"]
            saved_pct = (saved / baseline * 100.0) if baseline > 0 else 0.0
            vs_cell = f"saves ${saved:.6f} ({saved_pct:.1f}%)"
        rows.append(
            f"| {label} | {item['quality_mean']:.1f} | {item['latency_p50_ms']:.2f} | {item['latency_p95_ms']:.2f} | "
            f"{routing} | {cache_cell} | {item['strong_calls']}/{item['requests']} ({item['strong_call_rate'] * 100:.1f}%) | "
            f"${item['total_cost_usd']:.6f} | {vs_cell} |"
        )
    return "\n".join(rows)


def build_report(
    summary: dict,
    table: str,
    judge: Judge,
    health: dict,
    stats: dict,
    prompts: list[dict],
    args: argparse.Namespace,
    generated_utc: str,
) -> str:
    groups = sorted({item.get("cache_group") for item in prompts if item.get("cache_group")})
    group_sizes = Counter(item["cache_group"] for item in prompts if item.get("cache_group"))
    near_duplicate_requests = sum(count - 1 for count in group_sizes.values())
    base_prompts = len(prompts) - near_duplicate_requests
    repeat_share = (near_duplicate_requests / len(prompts) * 100.0) if prompts else 0.0
    quality_mode = (
        "offline proxy scorer (not a correctness measure)"
        if judge.mode == "offline"
        else f"LLM judge `{judge.model}`"
    )
    provider = "mock/offline" if health.get("offline") else "real provider"
    router_info = stats.get("router", {})
    pricing = stats.get("pricing", {})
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
        f"- Prompts: {len(prompts)} requests: {base_prompts} base prompts + {near_duplicate_requests} near-duplicate rewrites "
        f"across {len(groups)} cache groups ({repeat_share:.1f}% repeat requests).",
        f"- Quality scorer: {quality_mode}.",
        f"- Provider: {provider}. Health: `models={health.get('models')}`, latency settings on mock = "
        f"{stats.get('provider', {}).get('simulated_latency_ms', 'not applicable')} ms.",
        f"- Router: `{router_info.get('backend')}`, threshold {router_info.get('threshold')}, "
        f"small model `{health.get('models', {}).get('small')}`, strong model `{health.get('models', {}).get('strong')}`.",
        f"- Cache: hashed lexical embedding, threshold {args.cache_threshold}, TTL {args.cache_ttl_seconds:.0f}s, "
        f"capacity {args.cache_max_entries}. Bypassed for Routed; cleared before Routed + cache.",
        f"- Estimated prices: {price_bits or 'no price entries'}.",
        "",
        "## Reading these numbers",
        "",
        "- Quality is the mean answer score over all prompts, judged by the same scorer for every strategy. "
        "With the offline proxy, the score rewards reference overlap, structure and relevance, not factual truth.",
        f"- Cache hit rate depends on the prompt mix. This set deliberately contains {near_duplicate_requests} near-duplicate rewrites "
        f"({repeat_share:.1f}% of requests). A workload with fewer repeats gets fewer hits.",
        "- Mock provider latency is simulated by configuration (`MOCK_SMALL_LATENCY_MS`, `MOCK_STRONG_LATENCY_MS`). "
        "Latency includes the full local HTTP round trip. Real provider latency will differ.",
        "- Cost is estimated from token counts and configured prices, not from a provider invoice.",
        "- The `Routed` run uses header `x-router-cache: off`; the `Routed + cache` run starts with an empty cache.",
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

        with httpx.Client(base_url=base_url, timeout=180.0) as client:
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
            per_prompt: dict[str, dict] = {item["id"]: {"id": item["id"], "domain": item.get("domain"), "cache_group": item.get("cache_group"), "strategies": {}} for item in prompts}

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
                summary[name] = item_summary
                for row in rows:
                    trimmed = {key: value for key, value in row.items() if key not in ("id", "domain", "cache_group")}
                    per_prompt[row["id"]]["strategies"][name] = trimmed

            baseline_cost = summary["always_frontier"]["total_cost_usd"]
            for item in summary.values():
                saved = baseline_cost - item["total_cost_usd"]
                item["cost_saved_vs_always_frontier_usd"] = round(saved, 8)
                item["cost_saved_pct"] = round((saved / baseline_cost * 100.0) if baseline_cost > 0 else 0.0, 2)

            stats = client.get("/stats").json()
            quality_label = "offline proxy" if judge.mode == "offline" else f"LLM judge {judge.model}"
            table = markdown_table(summary, quality_label)
            report = build_report(summary, table, judge, health, stats, prompts, args, generated_utc)
            group_sizes = Counter(item["cache_group"] for item in prompts if item.get("cache_group"))
            near_duplicate_requests = sum(count - 1 for count in group_sizes.values())
            document = {
                "generated_utc": generated_utc,
                "evaluation": {
                    "prompts": len(prompts),
                    "base_prompts": len(prompts) - near_duplicate_requests,
                    "near_duplicate_requests": near_duplicate_requests,
                    "cache_groups": sorted({item.get("cache_group") for item in prompts if item.get("cache_group")}),
                    "judge": judge.describe(),
                    "server": {"base_url": base_url, "health": health, "spawned_mock": handle is not None},
                    "request": {"temperature": 0, "max_tokens": 512},
                    "spawned_router_backend": args.router_backend if handle is not None else None,
                    "pricing": stats.get("pricing", {}),
                    "router": stats.get("router", {}),
                    "provider": stats.get("provider", {}),
                },
                "summary": summary,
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
