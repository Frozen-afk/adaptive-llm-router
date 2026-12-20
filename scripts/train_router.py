#!/usr/bin/env python3
"""Train and evaluate the complexity router on LMSYS Chatbot Arena.

Shipped configuration (full balanced data, last 4 encoder layers + head, CPU):
    python scripts/train_router.py

Full fine-tune (all layers; needs more RAM or a GPU):
    python scripts/train_router.py --trainable-layers 0 --batch-size 16 --max-length 128

Smaller CPU run or quick smoke test:
    python scripts/train_router.py --max-train 100 --max-eval 40 --epochs 1 --batch-size 8 \
        --max-length 64 --trainable-layers 2 --threads 1

The script:
  1. downloads the public Arena parquet if needed and builds weak difficulty labels,
  2. trains a length heuristic and a hashed-embedding logistic baseline,
  3. optionally fine-tunes DeBERTa-v3-xsmall,
  4. evaluates on the held-out test split (never used for tuning),
  5. writes models/router_baseline.json, artifacts/router_deberta/,
     evals/router_metrics.json and evals/router_results.md.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from router_common import (  # noqa: E402
    DEFAULT_DATA_PATH,
    SOURCE_NAME,
    SOURCE_URL,
    STRONG_MODELS,
    classification_metrics,
    download_dataset,
    evaluate_length_on_test,
    format_router_report,
    load_examples,
    make_splits,
    predictions_from_probabilities,
    roc_auc,
    save_splits,
    sha256_file,
    tune_length_threshold,
    tune_threshold,
    utc_now,
)
from router.classifier import encode_texts_head_tail  # noqa: E402
from router.features import ROUTER_HASH_DIM, difficulty_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Arena parquet path (downloaded if missing)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=0, help="Limit the encoder train split (0 = all)")
    parser.add_argument("--max-eval", type=int, default=0, help="Limit validation/test for smoke tests (0 = all)")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--model-name", default="microsoft/deberta-v3-xsmall")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "router_deberta")
    parser.add_argument("--baseline-out", type=Path, default=ROOT / "models" / "router_baseline.json")
    parser.add_argument("--metrics-out", type=Path, default=ROOT / "evals" / "router_metrics.json")
    parser.add_argument("--report-out", type=Path, default=ROOT / "evals" / "router_results.md")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--trainable-layers", type=int, default=4, help="Unfreeze only the last N encoder layers (0 = full model)")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=1, help="Torch CPU threads (1 is fastest on the 2-vCPU test box)")
    parser.add_argument("--logreg-c", type=float, default=1.0, help="Fallback C when --logreg-alphas is empty")
    parser.add_argument(
        "--logreg-alphas",
        default="0.5,2,10,50,200",
        help="Comma-separated alpha (1/C) regularization grid for the baseline sweep",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _portable_path(path: Path) -> str:
    """Store repo-relative paths (never a local /workspace or home path)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _subset(records: list[dict], limit: int, seed: int, salt: int) -> list[dict]:
    if limit <= 0 or limit >= len(records):
        return list(records)
    shuffled = list(records)
    random.Random(seed + salt).shuffle(shuffled)
    subset = shuffled[:limit]
    # Keep at least one example of each class in tiny smoke runs.
    if len({item["label"] for item in subset}) < 2:
        for item in records:
            if item["label"] not in {entry["label"] for entry in subset}:
                subset[-1] = item
                break
    return subset


def train_encoder(train, val, test, args: argparse.Namespace, model_name: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "easy", 1: "hard"},
        label2id={"easy": 0, "hard": 1},
    )
    # Some checkpoints load in float16. AdamW with eps=1e-8 underflows in
    # float16 (the second step becomes NaN), so train in float32.
    model = model.float()
    total_params = sum(parameter.numel() for parameter in model.parameters())

    if args.trainable_layers > 0:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for layer in model.deberta.encoder.layer[-args.trainable_layers :]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        # Pooler and classifier are newly initialized, so they must be trained.
        for module in (model.pooler, model.classifier):
            for parameter in module.parameters():
                parameter.requires_grad = True
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    # Inverse-frequency class weights: the natural split is about 2:1 hard:easy.
    train_easy = sum(1 for item in train if item["label"] == 0)
    train_hard = sum(1 for item in train if item["label"] == 1)
    total_train = max(1, len(train))
    class_weights = torch.tensor(
        [
            total_train / (2.0 * train_easy) if train_easy else 0.0,
            total_train / (2.0 * train_hard) if train_hard else 0.0,
        ],
        dtype=torch.float32,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    print(
        f"[encoder] class weights easy={float(class_weights[0]):.3f} hard={float(class_weights[1]):.3f} "
        f"truncation=head_tail max_length={args.max_length}",
        flush=True,
    )

    def collate(batch):
        raw = encode_texts_head_tail(tokenizer, [item["text"] for item in batch], args.max_length)
        encoded = {name: torch.tensor(values, dtype=torch.long) for name, values in raw.items()}
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        return encoded

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        generator=generator,
    )

    def predict(texts: list[str]) -> list[float]:
        model.eval()
        outputs: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(texts), args.eval_batch_size):
                batch_texts = texts[start : start + args.eval_batch_size]
                raw = encode_texts_head_tail(tokenizer, batch_texts, args.max_length)
                encoded = {name: torch.tensor(values, dtype=torch.long) for name, values in raw.items()}
                logits = model(**encoded).logits
                probabilities = torch.softmax(logits, dim=-1)[:, 1]
                outputs.extend(float(value) for value in probabilities.cpu().tolist())
        return outputs

    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = total_steps - step
        return max(0.05, float(remaining) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    y_val = [item["label"] for item in val]
    y_test = [item["label"] for item in test]

    print(
        f"[encoder] model={model_name} train={len(train)} val={len(val)} test={len(test)} "
        f"trainable={trainable_params:,}/{total_params:,} params threads={args.threads}",
        flush=True,
    )
    training_start = time.perf_counter()
    epoch_history: list[dict] = []
    best_key: tuple | None = None
    best_state: dict | None = None
    best_val_metrics: dict | None = None
    best_threshold = 0.5
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        log_every = max(1, len(loader) // 5)
        for step, batch in enumerate(loader, start=1):
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            if step % log_every == 0 or step == len(loader):
                print(
                    f"[encoder] epoch {epoch}/{args.epochs} step {step}/{len(loader)} "
                    f"loss={running_loss / step:.4f} elapsed={time.perf_counter() - epoch_start:.1f}s",
                    flush=True,
                )

        val_probabilities = predict([item["text"] for item in val])
        threshold, val_metrics = tune_threshold(y_val, val_probabilities)
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(1, len(loader)), 4),
                "validation": val_metrics,
                "elapsed_seconds": round(time.perf_counter() - epoch_start, 2),
            }
        )
        key = (val_metrics["macro_f1"], val_metrics["balanced_accuracy"], val_metrics["accuracy"])
        print(
            f"[encoder] epoch {epoch} validation accuracy={val_metrics['accuracy']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} auroc={val_metrics['auroc']}",
            flush=True,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_val_metrics = val_metrics
            best_epoch = epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    assert best_state is not None and best_val_metrics is not None
    train_seconds = time.perf_counter() - training_start
    model.load_state_dict(best_state)

    # Evaluate and keep float32: float16 on CPU is slow and was only an
    # unverified assumption. The ONNX INT8 export is the fast CPU path.
    test_probabilities = predict([item["text"] for item in test])
    test_predictions = predictions_from_probabilities(test_probabilities, best_threshold)
    test_metrics = classification_metrics(y_test, test_predictions, test_probabilities, best_threshold)
    print(
        f"[encoder] test accuracy={test_metrics['accuracy']:.4f} macro_f1={test_metrics['macro_f1']:.4f} "
        f"auroc={test_metrics['auroc']} threshold={best_threshold:.2f}",
        flush=True,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    result = {
        "model_name": model_name,
        "model_dir": _portable_path(args.out_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "max_length": args.max_length,
        "truncation": "head_tail",
        "class_weights": {
            "easy": round(float(class_weights[0]), 4),
            "hard": round(float(class_weights[1]), 4),
            "method": "inverse class frequency: n / (2 * n_class)",
        },
        "trainable_layers": args.trainable_layers,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "threads": args.threads,
        "train_examples": len(train),
        "validation_examples": len(val),
        "test_examples": len(test),
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "validation": best_val_metrics,
        "test": test_metrics,
        "train_seconds": round(train_seconds, 1),
        "train_dtype": "float32",
        "saved_inference_dtype": "float32",
        "epoch_history": epoch_history,
        "seed": args.seed,
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps({"transformer": result, "generated_utc": utc_now()}, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")

    data_path: Path = args.data
    if not data_path.exists():
        print(f"[data] downloading {SOURCE_URL} -> {data_path}", flush=True)
        download_dataset(data_path, SOURCE_URL)
    data_hash = sha256_file(data_path)
    print(f"[data] loading {data_path} sha256={data_hash[:16]}...", flush=True)
    examples, data_stats = load_examples(data_path)
    splits = make_splits(examples, seed=args.seed)
    processed_path = save_splits(splits)

    train = _subset(splits["train"], args.max_train, args.seed, salt=0)
    val = _subset(splits["validation"], args.max_eval, args.seed, salt=1)
    test = _subset(splits["test"], args.max_eval, args.seed, salt=2)
    split_sizes = {"train": len(train), "validation": len(val), "test": len(test)}
    split_class_counts = {
        name: {"easy": sum(1 for item in group if item["label"] == 0), "hard": sum(1 for item in group if item["label"] == 1)}
        for name, group in (("train", train), ("validation", val), ("test", test))
    }
    print(f"[data] splits {split_sizes} class_counts={split_class_counts}", flush=True)

    train_texts = [item["text"] for item in train]
    val_texts = [item["text"] for item in val]
    test_texts = [item["text"] for item in test]
    y_train = [item["label"] for item in train]
    y_val = [item["label"] for item in val]
    y_test = [item["label"] for item in test]

    # 1) Rule baseline: prompt-length heuristic.
    length_threshold, length_val = tune_length_threshold(train_texts, y_train, val_texts, y_val)
    length_test = evaluate_length_on_test(test_texts, y_test, length_threshold)
    print(f"[baseline] length heuristic threshold={length_threshold} val={length_val['macro_f1']} test={length_test}")

    # 2) ML baseline: hashed n-gram embedding + logistic regression.
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from router.classifier import LinearHardnessBackend

    def build_features(texts: list[str]) -> "np.ndarray":
        return np.asarray([difficulty_features(text, dim=ROUTER_HASH_DIM) for text in texts], dtype=np.float32)

    feature_start = time.perf_counter()
    x_train, x_val, x_test = build_features(train_texts), build_features(val_texts), build_features(test_texts)
    # Capture this before encoder training starts; otherwise it would include
    # hundreds of seconds of DeBERTa training time.
    baseline_feature_seconds = time.perf_counter() - feature_start
    logreg_params = inspect.signature(LogisticRegression).parameters
    if "alpha" in logreg_params:
        # scikit-learn >= 1.10: alpha = 1 / C, and C is deprecated.
        penalty_mode = "alpha"
    elif "C" in logreg_params:
        # Older scikit-learn releases only accept C.
        penalty_mode = "C"
    else:
        raise RuntimeError("LogisticRegression has neither alpha nor C; check scikit-learn")
    from sklearn.model_selection import StratifiedKFold

    if args.logreg_alphas.strip():
        alphas = [float(part) for part in args.logreg_alphas.split(",") if part.strip()]
    else:
        alphas = [1.0 / max(args.logreg_c, 1e-9)]
    if not alphas or any(alpha <= 0 for alpha in alphas):
        raise SystemExit("--logreg-alphas must contain positive numbers")

    def make_classifier(alpha: float) -> LogisticRegression:
        if penalty_mode == "alpha":
            penalty_kwargs: dict = {"alpha": float(alpha)}
        else:
            penalty_kwargs = {"C": 1.0 / float(alpha)}
        return LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            solver="lbfgs",
            random_state=args.seed,
            **penalty_kwargs,
        )

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    alpha_sweep: list[dict] = []
    alpha_start = time.perf_counter()
    for alpha in alphas:
        cv_scores: list[float] = []
        for fold_train, fold_test in folds.split(x_train, y_train):
            fold_classifier = make_classifier(alpha)
            fold_classifier.fit(x_train[fold_train], [y_train[index] for index in fold_train])
            fold_probabilities = fold_classifier.predict_proba(x_train[fold_test])[:, 1].tolist()
            fold_auc = roc_auc([y_train[index] for index in fold_test], fold_probabilities)
            if fold_auc is not None:
                cv_scores.append(float(fold_auc))
        sweep_classifier = make_classifier(alpha)
        sweep_classifier.fit(x_train, y_train)
        sweep_probabilities = sweep_classifier.predict_proba(x_val)[:, 1].tolist()
        sweep_threshold, sweep_val = tune_threshold(y_val, sweep_probabilities)
        mean_auc = sum(cv_scores) / len(cv_scores) if cv_scores else 0.0
        variance = sum((score - mean_auc) ** 2 for score in cv_scores) / len(cv_scores) if cv_scores else 0.0
        entry = {
            "alpha": alpha,
            "C_equivalent": round(1.0 / alpha, 6),
            "validation": sweep_val,
            "validation_threshold": round(sweep_threshold, 4),
            "cv_auroc_mean": round(mean_auc, 4),
            "cv_auroc_std": round(variance ** 0.5, 4),
            "cv_auroc_folds": [round(score, 4) for score in cv_scores],
            "folds": len(cv_scores),
        }
        alpha_sweep.append(entry)
        print(
            f"[baseline] alpha={alpha:g} val_auroc={sweep_val['auroc']} "
            f"val_macro_f1={sweep_val['macro_f1']} cv_auroc={entry['cv_auroc_mean']:.4f}"
            f"+/-{entry['cv_auroc_std']:.4f}",
            flush=True,
        )
    # Pick alpha by validation AUROC (threshold-free), then validation macro-F1,
    # then mean CV AUROC. The test split is never used for this choice.
    best_entry = max(
        alpha_sweep,
        key=lambda item: (
            item["validation"]["auroc"] or 0.0,
            item["validation"]["macro_f1"],
            item["cv_auroc_mean"],
        ),
    )
    best_alpha = float(best_entry["alpha"])
    alpha_sweep_seconds = time.perf_counter() - alpha_start
    penalty_label = f"alpha={best_alpha:g}" if penalty_mode == "alpha" else f"C={1.0 / best_alpha:g} (alpha={best_alpha:g})"
    classifier = make_classifier(best_alpha)
    baseline_start = time.perf_counter()
    classifier.fit(x_train, y_train)
    baseline_fit_seconds = time.perf_counter() - baseline_start
    val_probabilities = classifier.predict_proba(x_val)[:, 1].tolist()
    embedding_threshold, embedding_val = tune_threshold(y_val, val_probabilities)
    test_probabilities = classifier.predict_proba(x_test)[:, 1].tolist()
    embedding_test = classification_metrics(
        y_test, predictions_from_probabilities(test_probabilities, embedding_threshold), test_probabilities, embedding_threshold
    )
    weights = [round(float(weight), 8) for weight in classifier.coef_[0]]
    bias = float(classifier.intercept_[0])
    artifact = {
        "type": "hashed_embedding_logreg",
        "version": 1,
        "created_utc": utc_now(),
        "hash_dim": ROUTER_HASH_DIM,
        "length_features": 6,
        "weights": weights,
        "bias": bias,
        "threshold": embedding_threshold,
        "metrics": {"validation": embedding_val, "test": embedding_test},
        "training": {
            "examples": len(train),
            "alpha": best_alpha,
            "alpha_sweep": alpha_sweep,
            "method": f"scikit-learn LogisticRegression({penalty_label}, class_weight='balanced', solver='lbfgs')",
            "sweep_seconds": round(alpha_sweep_seconds, 3),
            "fit_seconds": round(baseline_fit_seconds, 3),
            "feature_seconds": round(baseline_feature_seconds, 3),
            "seed": args.seed,
        },
    }
    args.baseline_out.parent.mkdir(parents=True, exist_ok=True)
    args.baseline_out.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    # Verify that the runtime loader gives the same numbers as scikit-learn.
    runtime_backend = LinearHardnessBackend(artifact)
    runtime_delta = max(
        abs(runtime_backend.predict_proba(text) - probability)
        for text, probability in zip(val_texts[:20], val_probabilities[:20])
    )
    print(
        f"[baseline] embedding logreg test accuracy={embedding_test['accuracy']:.4f} "
        f"macro_f1={embedding_test['macro_f1']:.4f} auroc={embedding_test['auroc']} runtime_delta={runtime_delta:.2e}",
        flush=True,
    )

    transformer_result = None
    if not args.skip_transformer:
        transformer_result = train_encoder(train, val, test, args, args.model_name)
    else:
        print("[encoder] skipped (--skip-transformer)", flush=True)

    sections = ", ".join(f"{name}={len(group)}" for name, group in splits.items())
    train_ratio = split_class_counts["train"]["hard"] / max(1, split_class_counts["train"]["easy"])
    test_ratio = split_class_counts["test"]["hard"] / max(1, split_class_counts["test"]["easy"])
    metrics_doc = {
        "generated_utc": utc_now(),
        "dataset": {
            "source": SOURCE_NAME,
            "source_url": SOURCE_URL,
            "sha256": data_hash,
            "data_path": _portable_path(data_path),
            "processed_path": _portable_path(processed_path),
            "seed": args.seed,
            "balancing": {
                "strategy": (
                    "natural stratified 70/15/15 split; class weights handle imbalance; "
                    "no hard undersampling"
                ),
                "train_hard_to_easy_ratio": round(train_ratio, 3),
                "test_hard_to_easy_ratio": round(test_ratio, 3),
            },
            "split_sizes": split_sizes,
            "split_class_counts": split_class_counts,
            "full_pool_sizes": {name: len(group) for name, group in splits.items()},
            **data_stats,
        },
        "baseline": {
            "length_heuristic": {"threshold": length_threshold, "validation": length_val, "test": length_test},
            "embedding_logreg": {
                "artifact": _portable_path(args.baseline_out),
                "hash_dim": ROUTER_HASH_DIM,
                "alpha": best_alpha,
                "alpha_sweep": alpha_sweep,
                "alpha_selection_rule": "highest validation AUROC, then validation macro-F1, then mean 5-fold CV AUROC",
                "threshold": embedding_threshold,
                "validation": embedding_val,
                "test": embedding_test,
                "sweep_seconds": round(alpha_sweep_seconds, 3),
                "fit_seconds": round(baseline_fit_seconds, 3),
                "feature_seconds": round(baseline_feature_seconds, 3),
                "runtime_vs_sklearn_max_abs_delta": runtime_delta,
            },
        },
        "transformer": transformer_result,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_threads": args.threads,
            "torch": _version("torch"),
            "transformers": _version("transformers"),
            "scikit_learn": _version("sklearn"),
            "numpy": _version("numpy"),
            "onnxruntime": _version("onnxruntime"),
        },
        "notes": [
            "Labels are weak proxies from Arena preferences: strong-model wins are hard, ties and weak-model wins are easy; tie (bothbad) rows are dropped.",
            "The validation and test splits keep the natural class ratio; only training uses class weights.",
            "The baseline alpha grid is tuned on validation with 5-fold CV AUROC error bars; the test split is never used for tuning.",
            "Domain tags are rule-based and are not part of this accuracy table.",
            sections + f" (full pool: { {k: len(v) for k, v in splits.items()} })." if (args.max_train or args.max_eval) else "All balanced examples are used.",
        ],
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(format_router_report(metrics_doc), encoding="utf-8")
    print(f"[done] wrote {args.baseline_out}, {args.metrics_out}, {args.report_out}", flush=True)


def _version(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except ImportError:
        return "not installed"


if __name__ == "__main__":
    main()
