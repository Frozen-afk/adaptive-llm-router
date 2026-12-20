# Router results

Generated: 2026-12-20T13:20:00Z

All numbers below are measured by `scripts/train_router.py` and `scripts/evaluate_router.py`.
The label is a weak proxy from Arena preferences, not a human difficulty rating.

## Dataset

- Source: agie-ai/lmsys-chatbot_arena_conversations (public mirror of lmsys/chatbot_arena_conversations)
- Source URL: https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations/resolve/main/data/train-00000-of-00001-f4a410a7274a9509.parquet
- SHA-256: `c105c2abd35ca21257620b8fa7215e43d47cebd0bdfcd9c900b15508989fb76e`
- Label rule: hard (1) when gpt-4 or claude-v1 wins a decisive pair; easy (0) when the other model wins or the outcome is a tie; tie (bothbad) rows are dropped
- Filters: English, turn=1, winner present (tie kept, tie (bothbad) dropped), exactly one side in strong models, prompt 1..8000 chars
- Rows: 33000 total, 5457 eligible strong-vs-weak pairs, 4952 unique prompts after dedup (113 conflicting groups dropped).
- Outcomes: {'strong_win': 3625, 'tie': 654, 'weak_win': 673}.
- Balancing: natural stratified 70/15/15 split; class weights handle imbalance; no hard undersampling (train hard:easy 2.734:1, test hard:easy 2.725:1, seed 42).
- Split sizes: train 3465, validation 742, test 745 (class counts: {'train': {'easy': 928, 'hard': 2537}, 'validation': {'easy': 199, 'hard': 543}, 'test': {'easy': 200, 'hard': 545}}).

## Accuracy on the held-out test split

| Router | Accuracy | Macro-F1 | Balanced accuracy | Hard F1 | Easy F1 | AUROC | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules: prompt-length heuristic | 0.549 | 0.495 | 0.507 | 0.660 | 0.331 | 0.514 | 10.00 tokens |
| Baseline: hashed n-gram embedding + logistic regression | 0.705 | 0.499 | 0.520 | 0.820 | 0.179 | 0.5123 | 0.49 |
| Fine-tuned encoder: microsoft/deberta-v3-xsmall | 0.659 | 0.542 | 0.541 | 0.774 | 0.310 | 0.5572 | 0.49 |
| ONNX Runtime encoder (INT8 dynamic quantized) | 0.269 | 0.212 | 0.500 | 0.000 | 0.423 | 0.5395 | 0.49 |

Confusion matrices are in `evals/router_metrics.json`.

## Baseline regularization sweep (validation + 5-fold CV on train)

Selected alpha (1/C): 200.0. Rule: highest validation AUROC, then validation macro-F1, then mean 5-fold CV AUROC. The test split was not used for selection.

| Alpha | C=1/alpha | Validation AUROC | Validation macro-F1 | CV AUROC mean +/- std | CV folds |
|---:|---:|---:|---:|---:|---|
| 0.5 | 2 | 0.526 | 0.5353 | 0.5276 +/- 0.0218 | 0.5397, 0.5252, 0.4861, 0.5450, 0.5418 |
| 2 | 0.5 | 0.5368 | 0.5219 | 0.5355 +/- 0.0209 | 0.5457, 0.5339, 0.4958, 0.5540, 0.5479 |
| 10 | 0.1 | 0.5451 | 0.5240 | 0.5413 +/- 0.0181 | 0.5474, 0.5390, 0.5075, 0.5595, 0.5529 |
| 50 | 0.02 | 0.5513 | 0.5216 | 0.5411 +/- 0.0112 | 0.5438, 0.5404, 0.5202, 0.5489, 0.5522 |
| 200 | 0.005 | 0.5526 | 0.5045 | 0.5411 +/- 0.0096 | 0.5452, 0.5412, 0.5244, 0.5409, 0.5540 |

## Fine-tuning setup

- Base model: `microsoft/deberta-v3-xsmall` (70,830,722 parameters).
- Trainable: full model (70,830,722 parameters).
- Train examples: 3465 (validation 742, test 745).
- Epochs: 5, best epoch 3 by validation auroc, batch size: 16, max length: 256 tokens, truncation: head_tail, class weights: {'easy': 1.8669, 'hard': 0.6829, 'method': 'inverse class frequency: n / (2 * n_class)'}, learning rate: 4e-05, weight decay: 0.01, warmup ratio: 0.1, Torch threads: 4.
- Training time: 302.3 s on CUDA (Tesla T4), dtype: float32.

| Epoch | Train loss | Validation accuracy | Validation macro-F1 | Validation AUROC | Seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6947 | 0.720 | 0.436 | 0.4873 | 59.7 |
| 2 | 0.6942 | 0.664 | 0.566 | 0.5749 | 60.3 |
| 3 | 0.6867 | 0.693 | 0.587 | 0.6038 | 59.5 |
| 4 | 0.6620 | 0.656 | 0.588 | 0.5934 | 61.0 |
| 5 | 0.6217 | 0.693 | 0.585 | 0.588 | 60.8 |

## Routing overhead (local CPU, single process)

Measured on the held-out test prompts after warm-up. `decide` includes domain tagging.

| Router | Samples | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| Hashed embedding + logistic regression | 60 | 0.68 ms | 3.82 ms | 1.13 ms |
| Fine-tuned DeBERTa-v3-xsmall (PyTorch) | 60 | 75.20 ms | 184.05 ms | 86.21 ms |
| Fine-tuned encoder (ONNX Runtime INT8) | 60 | 13.39 ms | 100.13 ms | 25.34 ms |

Latency note: Router.decide (complexity score + domain tag) on test prompts, single process, after warm-up. Includes Python overhead. CPU-only cloud VM; see environment.cpu_count.
