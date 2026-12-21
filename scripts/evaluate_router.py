#!/usr/bin/env python3
"""Re-evaluate saved router artifacts on the held-out test split and measure latency.

    python scripts/evaluate_router.py --latency-samples 60

This script reads the processed split written by scripts/train_router.py. It
recomputes test metrics from the saved artifacts (not from training memory),
benchmarks Router.decide (complexity + domain) and rewrites
evals/router_metrics.json and evals/router_results.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (ROOT, Path(__file__).resolve().parent):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from router_common import (  # noqa: E402
    PROCESSED_DIR,
    classification_metrics,
    evaluate_length_on_test,
    format_router_report,
    load_split,
    predictions_from_probabilities,
    utc_now,
)
from router.classifier import (  # noqa: E402
    LinearHardnessBackend,
    OnnxHardnessBackend,
    Router,
    TransformerHardnessBackend,
)
from router.config import ROOT as ROUTER_ROOT, Settings  # noqa: E402
from router.stats import percentile  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, default=ROUTER_ROOT / "evals" / "router_metrics.json")
    parser.add_argument("--report", type=Path, default=ROUTER_ROOT / "evals" / "router_results.md")
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR / "router_dataset.jsonl")
    parser.add_argument("--baseline", type=Path, default=ROUTER_ROOT / "models" / "router_baseline.json")
    parser.add_argument("--model-dir", type=Path, default=ROUTER_ROOT / "artifacts" / "router_deberta")
    parser.add_argument("--latency-samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-latency", action="store_true")
    return parser.parse_args()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROUTER_ROOT / path


def benchmark_router(router: Router, texts: list[str], samples: int, seed: int) -> dict:
    chosen = list(texts)
    if samples > 0 and samples < len(chosen):
        chosen = random.Random(seed).sample(chosen, samples)
    # Warm-up: load lazy paths, caches and BLAS kernels before timing.
    for text in chosen[: min(5, len(chosen))]:
        router.decide(text)
    timings_ms: list[float] = []
    for text in chosen:
        start = time.perf_counter()
        router.decide(text)
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        "n": len(chosen),
        "p50_ms": round(percentile(timings_ms, 0.50) or 0.0, 3),
        "p95_ms": round(percentile(timings_ms, 0.95) or 0.0, 3),
        "mean_ms": round(sum(timings_ms) / len(timings_ms), 3) if timings_ms else 0.0,
        "min_ms": round(min(timings_ms), 3) if timings_ms else 0.0,
        "max_ms": round(max(timings_ms), 3) if timings_ms else 0.0,
        "backend": router.backend.name,
    }


def main() -> None:
    args = parse_args()
    if not args.metrics.exists():
        raise SystemExit(f"Missing {args.metrics}. Run scripts/train_router.py first.")
    doc = json.loads(args.metrics.read_text(encoding="utf-8"))
    test = load_split("test", args.processed)
    texts = [item["text"] for item in test]
    y_test = [item["label"] for item in test]
    print(f"[eval] test examples: {len(test)}", flush=True)

    # 1) Length heuristic (rule baseline).
    length_threshold = float(doc["baseline"]["length_heuristic"]["threshold"])
    length_test = evaluate_length_on_test(texts, y_test, length_threshold)
    doc["baseline"]["length_heuristic"]["test"] = length_test
    print(f"[eval] length heuristic: accuracy={length_test['accuracy']:.4f} macro_f1={length_test['macro_f1']:.4f}")

    # 2) Hashed-embedding logistic regression.
    logreg_backend = LinearHardnessBackend.from_path(args.baseline)
    logreg_threshold = float(doc["baseline"]["embedding_logreg"]["threshold"])
    logreg_probs = [logreg_backend.predict_proba(text) for text in texts]
    logreg_test = classification_metrics(
        y_test,
        predictions_from_probabilities(logreg_probs, logreg_threshold),
        logreg_probs,
        logreg_threshold,
    )
    doc["baseline"]["embedding_logreg"]["test"] = logreg_test
    print(f"[eval] embedding logreg: accuracy={logreg_test['accuracy']:.4f} macro_f1={logreg_test['macro_f1']:.4f}")

    # 3) Fine-tuned encoder, if it was trained.
    transformer_info = doc.get("transformer")
    transformer_backend = None
    if transformer_info and (args.model_dir / "config.json").exists():
        # The trained artifact carries its own metrics.json. Merge it so the
        # report describes the current weights, not a previous encoder run.
        artifact_metrics_path = args.model_dir / "metrics.json"
        if artifact_metrics_path.exists():
            artifact_transformer = json.loads(artifact_metrics_path.read_text(encoding="utf-8")).get("transformer", {})
            if artifact_transformer:
                transformer_info = {**transformer_info, **artifact_transformer}
                doc["transformer"] = transformer_info
        max_length = int(transformer_info.get("max_length", 192))
        transformer_backend = TransformerHardnessBackend(args.model_dir, max_length=max_length)
        transformer_threshold = float(transformer_info["threshold"])
        start = time.perf_counter()
        transformer_probs = [transformer_backend.predict_proba(text) for text in texts]
        elapsed = time.perf_counter() - start
        transformer_test = classification_metrics(
            y_test,
            predictions_from_probabilities(transformer_probs, transformer_threshold),
            transformer_probs,
            transformer_threshold,
        )
        transformer_info["test"] = transformer_test
        transformer_info["test_inference_seconds_saved_artifact"] = round(elapsed, 2)
        doc["transformer"] = transformer_info
        print(
            f"[eval] transformer saved artifact: accuracy={transformer_test['accuracy']:.4f} "
            f"macro_f1={transformer_test['macro_f1']:.4f} ({elapsed:.1f}s for {len(test)} prompts)",
            flush=True,
        )
    else:
        print("[eval] transformer artifact not found; skipping encoder evaluation", flush=True)

    # 4) ONNX Runtime encoder (float32 export), if it was exported.
    onnx_backend = None
    onnx_info = None
    onnx_export_path = args.model_dir / "onnx_export.json"
    has_onnx = (args.model_dir / "model.onnx").exists() or (args.model_dir / "model_int8.onnx").exists()
    if transformer_info and has_onnx and (args.model_dir / "tokenizer.json").exists():
        try:
            onnx_backend = OnnxHardnessBackend(args.model_dir)
            onnx_threshold = float(transformer_info["threshold"])
            start = time.perf_counter()
            onnx_probs = [onnx_backend.predict_proba(text) for text in texts]
            elapsed = time.perf_counter() - start
            onnx_test = classification_metrics(
                y_test,
                predictions_from_probabilities(onnx_probs, onnx_threshold),
                onnx_probs,
                onnx_threshold,
            )
            onnx_info = {
                "threshold": onnx_threshold,
                "max_length": onnx_backend.max_length,
                "test": onnx_test,
                "test_inference_seconds_saved_artifact": round(elapsed, 2),
            }
            if onnx_export_path.exists():
                onnx_info.update(json.loads(onnx_export_path.read_text(encoding="utf-8")))
            doc["onnx"] = onnx_info
            print(
                f"[eval] ONNX saved artifact: accuracy={onnx_test['accuracy']:.4f} "
                f"macro_f1={onnx_test['macro_f1']:.4f} ({elapsed:.1f}s for {len(test)} prompts)",
                flush=True,
            )
        except Exception as exc:
            print(f"[eval] ONNX evaluation skipped: {type(exc).__name__}: {exc}", flush=True)
            onnx_backend = None
    else:
        print("[eval] ONNX artifact not found; skipping ONNX encoder evaluation", flush=True)

    if not args.skip_latency:
        latency = {
            "n_requested": args.latency_samples,
            "note": (
                "Router.decide (complexity score + domain tag) on test prompts, single process, "
                "after warm-up. Includes Python overhead. CPU-only cloud VM; see environment.cpu_count."
            ),
        }
        base_router = Router(
            Settings(
                router_backend="baseline",
                router_baseline_path=args.baseline,
                router_model_dir=args.model_dir,
            )
        )
        print("[eval] benchmarking baseline router...", flush=True)
        latency["embedding_logreg"] = benchmark_router(base_router, texts, args.latency_samples, args.seed)
        print(f"[eval] baseline latency: {latency['embedding_logreg']}", flush=True)
        if transformer_backend is not None:
            print("[eval] benchmarking transformer router (CPU inference, this can take a minute)...", flush=True)
            trans_router = Router(
                Settings(
                    router_backend="transformer",
                    router_model_dir=args.model_dir,
                    router_baseline_path=args.baseline,
                    router_max_length=int(transformer_info.get("max_length", 192)),
                )
            )
            latency["transformer"] = benchmark_router(trans_router, texts, args.latency_samples, args.seed)
            print(f"[eval] transformer latency: {latency['transformer']}", flush=True)
        if onnx_backend is not None:
            print("[eval] benchmarking ONNX Runtime router...", flush=True)
            onnx_router = Router(
                Settings(
                    router_backend="onnx",
                    router_model_dir=args.model_dir,
                    router_baseline_path=args.baseline,
                )
            )
            latency["onnx"] = benchmark_router(onnx_router, texts, args.latency_samples, args.seed)
            print(f"[eval] ONNX latency: {latency['onnx']}", flush=True)
        doc["latency"] = latency

    doc["evaluated_utc"] = utc_now()
    args.metrics.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    args.report.write_text(format_router_report(doc), encoding="utf-8")
    print(f"[done] wrote {args.metrics} and {args.report}", flush=True)


if __name__ == "__main__":
    main()
