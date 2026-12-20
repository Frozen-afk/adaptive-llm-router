#!/usr/bin/env python3
"""Sweep the cache threshold for one embedder (paraphrase hits vs false hits).

Runs the routed+cache strategy on the eval prompts for each threshold on a
spawned offline mock server with zero simulated provider latency. Writes a JSON
and Markdown table so the ONNX cache threshold choice is measured, not guessed.

    python evals/sweep_cache_threshold.py --cache-embedder onnx \
        --cache-onnx-model-dir artifacts/cache_onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = Path(__file__).resolve().parent
for entry in (ROOT, EVALS_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_evals as harness  # noqa: E402
from judge import Judge  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=harness.PROMPTS_PATH)
    parser.add_argument(
        "--thresholds",
        default="0.60,0.65,0.70,0.75,0.78,0.80,0.82,0.85,0.86,0.90",
        help="Comma-separated cache thresholds to test",
    )
    parser.add_argument("--cache-embedder", choices=("hash", "onnx"), default="onnx")
    parser.add_argument("--cache-onnx-model-dir", type=Path, default=ROOT / "artifacts" / "cache_onnx")
    parser.add_argument("--router-backend", choices=("baseline", "transformer", "onnx", "auto"), default="baseline")
    parser.add_argument("--router-threshold", type=float, default=None)
    parser.add_argument("--cache-ttl-seconds", type=float, default=3600.0)
    parser.add_argument("--cache-max-entries", type=int, default=512)
    parser.add_argument("--cache-embedding-dim", type=int, default=512)
    parser.add_argument("--out-prefix", type=Path, default=EVALS_DIR / "cache_threshold_sweep")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def sweep(args: argparse.Namespace, prompts: list[dict], thresholds: list[float], judge: Judge) -> list[dict]:
    points: list[dict] = []
    for threshold in thresholds:
        server_args = SimpleNamespace(
            prompts=args.prompts,
            limit=args.limit,
            router_backend=args.router_backend,
            router_threshold=args.router_threshold,
            cache_threshold=threshold,
            cache_ttl_seconds=args.cache_ttl_seconds,
            cache_max_entries=args.cache_max_entries,
            cache_embedding_dim=args.cache_embedding_dim,
            cache_embedder=args.cache_embedder,
            cache_onnx_model_dir=args.cache_onnx_model_dir,
            small_latency_ms=0.0,
            strong_latency_ms=0.0,
        )
        handle = harness.start_mock_server(server_args)
        try:
            with httpx.Client(base_url=handle.base_url, timeout=180.0) as client:
                health = client.get("/health").json()
                models = health["models"]
                rows, summary = harness.run_strategy(
                    "routed_cached",
                    f"{args.cache_embedder} @ {threshold:.2f}",
                    client,
                    prompts,
                    models["auto"],
                    models["strong"],
                    judge,
                    cache_bypass=False,
                    progress=False,
                )
            safety = harness.cache_safety_metrics(rows)
            point = {
                "threshold": threshold,
                "embedder": args.cache_embedder,
                "requests": summary["requests"],
                "cache_hits": summary["cache_hits"],
                "cache_hit_rate": summary["cache_hit_rate"],
                "expected_hit_rate": safety["expected_hit_rate"],
                "near_duplicate": safety["near_duplicate"],
                "semantic_paraphrase": safety["semantic_paraphrase"],
                "hard_negative": safety["hard_negative"],
                "base_hits": safety["base_hits"],
                "quality_mean": summary["quality_mean"],
                "latency_p50_ms": summary["latency_p50_ms"],
                "latency_p95_ms": summary["latency_p95_ms"],
                "routing_p50_ms": summary["routing_p50_ms"],
                "routing_p95_ms": summary["routing_p95_ms"],
                "total_cost_usd": summary["total_cost_usd"],
            }
            points.append(point)
            print(
                f"[sweep] threshold={threshold:.2f} near={point['near_duplicate']['hits']}/"
                f"{point['near_duplicate']['attempts']} para={point['semantic_paraphrase']['hits']}/"
                f"{point['semantic_paraphrase']['attempts']} hard_false="
                f"{point['hard_negative']['false_hits']}/{point['hard_negative']['attempts']} "
                f"base_hits={point['base_hits']}",
                flush=True,
            )
        finally:
            handle.close()
    return points


def markdown(points: list[dict], args: argparse.Namespace) -> str:
    lines = [
        "# Cache threshold sweep",
        "",
        f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
        f"- Embedder: `{args.cache_embedder}`. Router backend: `{args.router_backend}`. "
        "Spawned offline mock provider with 0 ms simulated latency.",
        "- Each row is one routed+cache pass over the eval prompts with a fresh cache.",
        "- Hard-negative false hits and base-request hits should stay at 0. "
        "Paraphrase hits are true paraphrases that are safe to serve from cache.",
        "",
        "| Threshold | Near-duplicate hits | Paraphrase hits | Hard-negative false hits | Base hits | Expected-hit rate | Cache hit rate | Latency p50 / p95 (ms) | Quality | Cost (USD) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for point in points:
        lines.append(
            f"| {point['threshold']:.2f} | {point['near_duplicate']['hits']}/{point['near_duplicate']['attempts']} | "
            f"{point['semantic_paraphrase']['hits']}/{point['semantic_paraphrase']['attempts']} | "
            f"{point['hard_negative']['false_hits']}/{point['hard_negative']['attempts']} | {point['base_hits']} | "
            f"{point['expected_hit_rate'] * 100:.1f}% | {point['cache_hit_rate'] * 100:.1f}% | "
            f"{point['latency_p50_ms']:.2f} / {point['latency_p95_ms']:.2f} | {point['quality_mean']:.1f} | "
            f"${point['total_cost_usd']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    prompts = harness.load_prompts(args.prompts, args.limit)
    if not prompts:
        raise SystemExit("No prompts loaded.")
    thresholds = [float(part) for part in args.thresholds.split(",") if part.strip()]
    judge = Judge.from_env("offline")
    started = time.time()
    try:
        points = sweep(args, prompts, thresholds, judge)
    finally:
        judge.close()
    document = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - started, 1),
        "cache_embedder": args.cache_embedder,
        "router_backend": args.router_backend,
        "provider_delay_ms": 0.0,
        "thresholds": thresholds,
        "points": points,
    }
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out_prefix.with_suffix(".json")
    md_path = args.out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    md_path.write_text(markdown(points, args) + "\n", encoding="utf-8")
    print(f"[done] wrote {json_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
