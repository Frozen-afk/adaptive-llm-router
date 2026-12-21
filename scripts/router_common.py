"""Shared data, metric and report helpers for router train/evaluate scripts."""

from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE_URL = (
    "https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations/"
    "resolve/main/data/train-00000-of-00001-f4a410a7274a9509.parquet"
)
SOURCE_NAME = "agie-ai/lmsys-chatbot_arena_conversations (public mirror of lmsys/chatbot_arena_conversations)"
STRONG_MODELS = ("gpt-4", "claude-v1")
TIE_OUTCOMES = ("tie",)
DROPPED_OUTCOMES = ("tie (bothbad)",)
LABEL_RULE = (
    "hard (1) when gpt-4 or claude-v1 wins a decisive pair; easy (0) when the other model "
    "wins or the outcome is a tie; tie (bothbad) rows are dropped"
)
DEFAULT_DATA_PATH = ROOT / "data" / "arena.parquet"
PROCESSED_DIR = ROOT / "data" / "processed"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(path: Path = DEFAULT_DATA_PATH, url: str = SOURCE_URL) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "adaptive-llm-router/0.1"})
    with urllib.request.urlopen(request, timeout=180) as response, open(path, "wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    return path


def _normalise_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_examples(path: Path, strong_models: tuple[str, ...] = STRONG_MODELS) -> tuple[list[dict], dict]:
    """Load LMSYS rows and weak-label them from strong-vs-weak outcomes.

    hard (1) = the strong model (gpt-4 or claude-v1) won the pair.
    easy (0) = the weak model won, or the pair was a tie, because routing to
    the cheap model did not lose quality. 'tie (bothbad)' means even the
    strong model failed, so those rows are dropped as ambiguous/hard.

    Filters: English, first turn, winner present (tie (bothbad) dropped),
    exactly one side is a strong model, non-empty prompt <= 8000 characters.
    Exact duplicate prompts are grouped; conflicting-label groups are dropped.
    """
    import pyarrow.parquet as pq

    strong = set(strong_models)
    table = pq.read_table(
        path,
        columns=["question_id", "model_a", "model_b", "winner", "turn", "language", "conversation_a"],
    )
    rows = table.to_pylist()
    eligible = 0
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["turn"] != 1 or row["language"] != "English":
            continue
        winner = row["winner"]
        if winner in DROPPED_OUTCOMES:
            continue
        if winner not in ("model_a", "model_b") and winner not in TIE_OUTCOMES:
            continue
        model_a, model_b = row["model_a"], row["model_b"]
        if (model_a in strong) == (model_b in strong):
            continue
        prompt = ""
        for message in row["conversation_a"]:
            if message.get("role") == "user":
                prompt = (message.get("content") or "").strip()
                break
        if not prompt or len(prompt) > 8000:
            continue
        eligible += 1
        if winner in TIE_OUTCOMES:
            label = 0
            winner_model = "tie"
            outcome = winner
        else:
            winner_model = model_a if winner == "model_a" else model_b
            label = 1 if winner_model in strong else 0
            outcome = "strong_win" if label == 1 else "weak_win"
        record = {
            "id": row["question_id"],
            "text": prompt,
            "label": label,
            "label_name": "hard" if label == 1 else "easy",
            "outcome": outcome,
            "model_a": model_a,
            "model_b": model_b,
            "winner_model": winner_model,
        }
        groups[_normalise_prompt(prompt)].append(record)

    examples: list[dict] = []
    conflicting = 0
    duplicate_rows = 0
    for records in groups.values():
        labels = {record["label"] for record in records}
        if len(labels) > 1:
            conflicting += 1
            continue
        duplicate_rows += len(records) - 1
        examples.append(sorted(records, key=lambda record: record["id"])[0])
    examples.sort(key=lambda record: (record["label"], record["id"]))
    outcome_counts: dict[str, int] = defaultdict(int)
    for record in examples:
        outcome_counts[str(record.get("outcome", "unknown"))] += 1
    stats = {
        "source_rows": len(rows),
        "eligible_strong_vs_weak_pairs": eligible,
        "unique_after_dedup": len(examples),
        "conflicting_label_groups_dropped": conflicting,
        "duplicate_rows_removed": duplicate_rows,
        "label_rule": LABEL_RULE,
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "class_counts": {
            "easy": sum(1 for record in examples if record["label"] == 0),
            "hard": sum(1 for record in examples if record["label"] == 1),
        },
        "strong_models": list(strong_models),
        "filters": "English, turn=1, winner present (tie kept, tie (bothbad) dropped), exactly one side in strong models, prompt 1..8000 chars",
    }
    return examples, stats


def make_splits(
    examples: list[dict],
    seed: int = 42,
    hard_to_easy_ratio: float | None = None,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> dict[str, list[dict]]:
    """Stratified natural split. The test split is never resampled or tuned on.

    Class imbalance is handled by class weights (or, optionally, by capping
    hard examples in the training split only via ``hard_to_easy_ratio``). The
    validation and test splits keep the natural hard:easy proportion.
    """
    rng = random.Random(seed)
    easy = sorted([e for e in examples if e["label"] == 0], key=lambda e: e["id"])
    hard = sorted([e for e in examples if e["label"] == 1], key=lambda e: e["id"])
    rng.shuffle(easy)
    rng.shuffle(hard)

    splits = {"train": [], "validation": [], "test": []}
    for group in (easy, hard):
        n = len(group)
        n_train = int(n * train_fraction)
        n_val = int(n * val_fraction)
        splits["train"].extend(group[:n_train])
        splits["validation"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])
    if hard_to_easy_ratio is not None:
        train_easy = [item for item in splits["train"] if item["label"] == 0]
        train_hard = [item for item in splits["train"] if item["label"] == 1]
        keep_hard = min(len(train_hard), int(round(hard_to_easy_ratio * len(train_easy))))
        rng.shuffle(train_hard)
        splits["train"] = train_easy + train_hard[:keep_hard]
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def save_splits(splits: dict[str, list[dict]], directory: Path = PROCESSED_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "router_dataset.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for split_name in ("train", "validation", "test"):
            for example in splits[split_name]:
                record = {"split": split_name, **example}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_split(split_name: str, path: Path | None = None) -> list[dict]:
    path = path or (PROCESSED_DIR / "router_dataset.jsonl")
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") == split_name:
                records.append(record)
    return records


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def roc_auc(y_true: list[int], scores: list[float]) -> float | None:
    """Rank-based AUROC with average ranks for ties."""
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[position]]:
            end += 1
        average_rank = (position + end) / 2.0 + 1.0
        for index in order[position : end + 1]:
            ranks[index] = average_rank
        position = end + 1
    rank_sum_positive = sum(rank for rank, label in zip(ranks, y_true) if label == 1)
    return (rank_sum_positive - positives * (positives + 1) / 2.0) / (positives * negatives)


def classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    scores: list[float] | None = None,
    threshold: float | None = None,
) -> dict:
    tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 1)
    fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 1)
    tn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 0)
    fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 0)
    hard_precision = _safe_div(tp, tp + fp)
    hard_recall = _safe_div(tp, tp + fn)
    hard_f1 = _safe_div(2 * hard_precision * hard_recall, hard_precision + hard_recall)
    easy_precision = _safe_div(tn, tn + fn)
    easy_recall = _safe_div(tn, tn + fp)
    easy_f1 = _safe_div(2 * easy_precision * easy_recall, easy_precision + easy_recall)
    macro_f1 = (hard_f1 + easy_f1) / 2.0
    balanced_accuracy = (hard_recall + easy_recall) / 2.0
    auc = roc_auc(y_true, scores) if scores is not None else None
    return {
        "n": len(y_true),
        "accuracy": round(_safe_div(tp + tn, len(y_true)), 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "hard_f1": round(hard_f1, 4),
        "easy_f1": round(easy_f1, 4),
        "hard_precision": round(hard_precision, 4),
        "hard_recall": round(hard_recall, 4),
        "easy_precision": round(easy_precision, 4),
        "easy_recall": round(easy_recall, 4),
        "auroc": round(auc, 4) if auc is not None else None,
        "threshold": round(float(threshold), 4) if threshold is not None else None,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "positive_rate": round(_safe_div(sum(y_true), len(y_true)), 4),
    }


def predictions_from_probabilities(probabilities: list[float], threshold: float) -> list[int]:
    return [1 if probability >= threshold else 0 for probability in probabilities]


def tune_threshold(y_true: list[int], probabilities: list[float]) -> tuple[float, dict]:
    """Pick the probability threshold with the best validation macro-F1."""
    best_threshold = 0.5
    best_metrics: dict | None = None
    best_key: tuple | None = None
    for step in range(5, 96):
        threshold = step / 100.0
        metrics = classification_metrics(
            y_true, predictions_from_probabilities(probabilities, threshold), probabilities, threshold
        )
        key = (metrics["macro_f1"], metrics["balanced_accuracy"], metrics["accuracy"], -abs(threshold - 0.5))
        if best_key is None or key > best_key:
            best_key, best_threshold, best_metrics = key, threshold, metrics
    assert best_metrics is not None
    return best_threshold, best_metrics


def length_predictions(texts: list[str], threshold: float) -> list[int]:
    return [1 if len(text.split()) > threshold else 0 for text in texts]


def tune_length_threshold(train_texts: list[str], y_train: list[int], val_texts: list[str], y_val: list[int]) -> tuple[float, dict]:
    train_counts = [len(text.split()) for text in train_texts]
    val_counts = [len(text.split()) for text in val_texts]
    candidates = sorted(set(range(1, 101)) | {int(count) for count in train_counts})
    best_threshold, best_metrics, best_key = 10.0, None, None
    for threshold in candidates:
        predictions = [1 if count > threshold else 0 for count in val_counts]
        metrics = classification_metrics(y_val, predictions, val_counts, threshold)
        key = (metrics["macro_f1"], metrics["balanced_accuracy"], metrics["accuracy"], -abs(threshold - 10))
        if best_key is None or key > best_key:
            best_key, best_threshold, best_metrics = key, float(threshold), metrics
    assert best_metrics is not None
    return best_threshold, best_metrics


def evaluate_length_on_test(test_texts: list[str], y_test: list[int], threshold: float) -> dict:
    counts = [len(text.split()) for text in test_texts]
    predictions = [1 if count > threshold else 0 for count in counts]
    return classification_metrics(y_test, predictions, counts, threshold)


def format_router_report(metrics: dict) -> str:
    dataset = metrics["dataset"]
    baseline = metrics["baseline"]
    transformer = metrics.get("transformer")
    latency = metrics.get("latency", {})

    def latency_cell(key: str, field: str) -> str:
        entry = latency.get(key)
        if not entry or entry.get(field) is None:
            return "not measured"
        return f"{entry[field]:.2f} ms"

    def row(label: str, result: dict, extra: str = "") -> str:
        auroc = result["auroc"] if result.get("auroc") is not None else "n/a"
        return (
            f"| {label} | {result['accuracy']:.3f} | {result['macro_f1']:.3f} | "
            f"{result['balanced_accuracy']:.3f} | {result['hard_f1']:.3f} | {result['easy_f1']:.3f} | "
            f"{auroc} | {result['threshold']:.2f}{extra} |"
        )

    lines = [
        "# Router results",
        "",
        f"Generated: {metrics['generated_utc']}",
        "",
        "All numbers below are measured by `scripts/train_router.py` and `scripts/evaluate_router.py`.",
        "The label is a weak proxy from Arena preferences, not a human difficulty rating.",
        "",
        "## Dataset",
        "",
        f"- Source: {dataset['source']}",
        f"- Source URL: {dataset['source_url']}",
        f"- SHA-256: `{dataset['sha256']}`",
        f"- Label rule: {dataset['label_rule']}",
        f"- Filters: {dataset['filters']}",
        f"- Rows: {dataset['source_rows']} total, {dataset['eligible_strong_vs_weak_pairs']} eligible strong-vs-weak pairs, "
        f"{dataset['unique_after_dedup']} unique prompts after dedup "
        f"({dataset['conflicting_label_groups_dropped']} conflicting groups dropped).",
        f"- Outcomes: {dataset.get('outcome_counts', 'n/a')}.",
        f"- Balancing: {dataset['balancing'].get('strategy', 'n/a')} "
        f"(train hard:easy {dataset['balancing'].get('train_hard_to_easy_ratio', 'n/a')}:1, "
        f"test hard:easy {dataset['balancing'].get('test_hard_to_easy_ratio', 'n/a')}:1, seed {dataset['balancing'].get('seed', dataset.get('seed', dataset.get('seed', 'n/a')))}).",
        f"- Split sizes: train {dataset['split_sizes']['train']}, validation {dataset['split_sizes']['validation']}, test {dataset['split_sizes']['test']} "
        f"(class counts: {dataset['split_class_counts']}).",
        "",
        "## Accuracy on the held-out test split",
        "",
        "| Router | Accuracy | Macro-F1 | Balanced accuracy | Hard F1 | Easy F1 | AUROC | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row("Rules: prompt-length heuristic", baseline["length_heuristic"]["test"], " tokens"),
        row("Baseline: hashed n-gram embedding + logistic regression", baseline["embedding_logreg"]["test"]),
    ]
    onnx_result = metrics.get("onnx")
    if transformer:
        lines.append(row(f"Fine-tuned encoder: {transformer['model_name']}", transformer["test"]))
        if onnx_result:
            lines.append(row("ONNX Runtime encoder (float32 export)", onnx_result["test"]))
    else:
        lines.append("| Fine-tuned encoder | not trained in this run | | | | | | |")

    lines += ["", "Confusion matrices are in `evals/router_metrics.json`.", ""]
    sweep = baseline["embedding_logreg"].get("alpha_sweep")
    if sweep:
        lines += [
            "## Baseline regularization sweep (validation + 5-fold CV on train)",
            "",
            f"Selected alpha (1/C): {baseline['embedding_logreg'].get('alpha')}. Rule: "
            f"{baseline['embedding_logreg'].get('alpha_selection_rule', 'highest validation AUROC')}. "
            "The test split was not used for selection.",
            "",
            "| Alpha | C=1/alpha | Validation AUROC | Validation macro-F1 | CV AUROC mean +/- std | CV folds |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for item in sweep:
            lines.append(
                f"| {item['alpha']:g} | {item['C_equivalent']:g} | {item['validation']['auroc']} | "
                f"{item['validation']['macro_f1']:.4f} | {item['cv_auroc_mean']:.4f} +/- {item['cv_auroc_std']:.4f} | "
                f"{', '.join(f'{score:.4f}' for score in item['cv_auroc_folds'])} |"
            )
        lines.append("")
    if transformer:
        device = str(transformer.get("device", "cpu"))
        if device == "cuda":
            hardware = f"CUDA ({transformer.get('gpu_name', 'GPU')})"
        else:
            hardware = f"{metrics['environment']['cpu_count']} logical CPUs"
        best_epoch = transformer.get("best_epoch")
        selection = transformer.get("selection_metric", "validation loss")
        best_epoch_text = f", best epoch {best_epoch} by validation {selection}" if best_epoch is not None else ""
        lines += [
            "## Fine-tuning setup",
            "",
            f"- Base model: `{transformer['model_name']}` ({transformer['total_params']:,} parameters).",
            f"- Trainable: {transformer['trainable_params']:,} parameters; "
            f"{transformer['trainable_layers']} of 12 encoder layers plus pooler and classifier."
            if transformer["trainable_layers"]
            else f"- Trainable: full model ({transformer['total_params']:,} parameters).",
            f"- Train examples: {transformer['train_examples']} (validation {transformer['validation_examples']}, test {transformer['test_examples']}).",
            f"- Epochs: {transformer['epochs']}{best_epoch_text}, batch size: {transformer['batch_size']}, max length: {transformer['max_length']} tokens, "
            f"truncation: {transformer.get('truncation', 'head')}, class weights: {transformer.get('class_weights', 'none')}, "
            f"learning rate: {transformer['learning_rate']}, weight decay: {transformer.get('weight_decay', 'n/a')}, "
            f"warmup ratio: {transformer.get('warmup_ratio', 'n/a')}, Torch threads: {transformer['threads']}.",
            f"- Training time: {transformer['train_seconds']:.1f} s on {hardware}, dtype: {transformer.get('train_dtype', 'float32')}.",
            "",
            "| Epoch | Train loss | Validation accuracy | Validation macro-F1 | Validation AUROC | Seconds |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for item in transformer["epoch_history"]:
            validation = item["validation"]
            lines.append(
                f"| {item['epoch']} | {item['train_loss']:.4f} | {validation['accuracy']:.3f} | "
                f"{validation['macro_f1']:.3f} | {validation['auroc'] if validation['auroc'] is not None else 'n/a'} | "
                f"{item['elapsed_seconds']:.1f} |"
            )
        lines.append("")

    if latency:
        lines += [
            "## Routing overhead (local CPU, single process)",
            "",
            "Measured on the held-out test prompts after warm-up. `decide` includes domain tagging.",
            "",
            "| Router | Samples | p50 | p95 | Mean |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, label in (
            ("embedding_logreg", "Hashed embedding + logistic regression"),
            ("transformer", "Fine-tuned DeBERTa-v3-xsmall (PyTorch)"),
            ("onnx", "Fine-tuned encoder (ONNX Runtime, float32)"),
        ):
            entry = latency.get(key)
            if not entry:
                continue
            entry_p50 = entry.get('p50_ms', entry.get('p50'))
            entry_p95 = entry.get('p95_ms', entry.get('p95'))
            entry_mean = entry.get('mean_ms', entry.get('mean'))
            lines.append(
                f"| {label} | {entry['n']} | {entry_p50:.2f} ms | {entry_p95:.2f} ms | {entry_mean:.2f} ms |"
            )
        lines += [
            "",
            f"Latency note: {latency.get('note', '')}",
            "",
        ]
    return "\n".join(lines)
