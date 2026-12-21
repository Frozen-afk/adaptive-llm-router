# Router results

Generated: 2026-12-21T04:26:23Z

All numbers below are measured by `scripts/train_router.py` and `scripts/evaluate_router.py`.
The label is a weak proxy from Arena preferences, not a human difficulty rating.

## Dataset

- Source: agie-ai/lmsys-chatbot_arena_conversations (public mirror of lmsys/chatbot_arena_conversations)
- Source URL: https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations/resolve/main/data/train-00000-of-00001-f4a410a7274a9509.parquet
- SHA-256: `c105c2abd35ca21257620b8fa7215e43d47cebd0bdfcd9c900b15508989fb76e`
- Label rule: hard (1) when gpt-4 or claude-v1 wins a decisive pair; easy (0) when the other model wins or the outcome is a tie; tie (bothbad) rows are dropped
- Filters: English, turn=1, winner present (tie kept, tie (bothbad) dropped), exactly one side in strong models, prompt 1..8000 chars
- Rows: 110846 total, 10643 eligible strong-vs-weak pairs, 4952 unique prompts after dedup (174 conflicting groups dropped).
- Outcomes: None.
- Balancing: class weights (train hard:easy inverse class frequency: n / (2 * n_class):1, test hard:easy natural:1, seed 42).
- Split sizes: train 3464, validation 741, test 747 (class counts: {'train': {'easy': 2583, 'hard': 881}, 'validation': {'easy': 545, 'hard': 196}, 'test': {'easy': 549, 'hard': 198}}).

## Accuracy on the held-out test split

| Router | Accuracy | Macro-F1 | Balanced accuracy | Hard F1 | Easy F1 | AUROC | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules: prompt-length heuristic | 0.549 | 0.495 | 0.506 | 0.660 | 0.330 | 0.5117 | 10.00 tokens |
| Baseline: hashed n-gram embedding + logistic regression | 0.438 | 0.429 | 0.485 | 0.499 | 0.360 | 0.5097 | 0.50 |
| Fine-tuned encoder: microsoft/deberta-v3-xsmall | 0.269 | 0.212 | 0.500 | 0.000 | 0.424 | 0.5224 | 0.63 |
| ONNX Runtime encoder (INT8 dynamic quantized) | 0.269 | 0.212 | 0.500 | 0.000 | 0.424 | 0.5367 | 0.63 |

Confusion matrices are in `evals/router_metrics.json`.

## Fine-tuning setup

- Base model: `microsoft/deberta-v3-xsmall` (70,830,722 parameters).
- Trainable: full model (70,830,722 parameters).
- Train examples: 25520 (validation 5474, test 5482).
- Epochs: 4, best epoch 4 by validation auroc, batch size: 32, max length: 256 tokens, truncation: head_tail, class weights: {'easy': 1.0, 'hard': 1.0, 'method': 'none'}, learning rate: 3e-05, weight decay: 0.01, warmup ratio: 0.1, Torch threads: 4.
- Training time: 2352.4 s on CUDA (Tesla T4), dtype: float32.

| Epoch | Train loss | Validation accuracy | Validation macro-F1 | Validation AUROC | Seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6706 | 0.554 | 0.551 | 0.5888 | 582.5 |
| 2 | 0.6585 | 0.559 | 0.555 | 0.5931 | 589.1 |
| 3 | 0.6536 | 0.554 | 0.551 | 0.5945 | 589.5 |
| 4 | 0.6435 | 0.558 | 0.555 | 0.5965 | 590.0 |

## Routing overhead (local CPU, single process)

Measured on the held-out test prompts after warm-up. `decide` includes domain tagging.

| Router | Samples | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| Hashed embedding + logistic regression | 60 | 0.60 ms | 4.45 ms | 1.16 ms |
| Fine-tuned DeBERTa-v3-xsmall (PyTorch) | 60 | 69.73 ms | 198.11 ms | 88.16 ms |
| Fine-tuned encoder (ONNX Runtime INT8) | 60 | 16.42 ms | 196.84 ms | 38.50 ms |

Latency note: Router.decide (complexity score + domain tag) on test prompts, single process, after warm-up. Includes Python overhead. CPU-only cloud VM; see environment.cpu_count.
