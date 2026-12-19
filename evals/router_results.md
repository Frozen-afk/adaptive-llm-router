# Router results

Generated: 2026-12-19T14:16:03Z

All numbers below are measured by `scripts/train_router.py` and `scripts/evaluate_router.py`.
The label is a weak proxy from Arena preferences, not a human difficulty rating.

## Dataset

- Source: agie-ai/lmsys-chatbot_arena_conversations (public mirror of lmsys/chatbot_arena_conversations)
- Source URL: https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations/resolve/main/data/train-00000-of-00001-f4a410a7274a9509.parquet
- SHA-256: `c105c2abd35ca21257620b8fa7215e43d47cebd0bdfcd9c900b15508989fb76e`
- Label rule: hard (1) when gpt-4 or claude-v1 wins; easy (0) when the other model wins
- Filters: English, turn=1, decisive winner, exactly one side in strong models, prompt 1..8000 chars
- Rows: 33000 total, 4716 eligible strong-vs-weak pairs, 4357 unique prompts after dedup (55 conflicting groups dropped).
- Balancing: hard:easy = 2.0:1, seed 42.
- Split sizes: train 1414, validation 303, test 305.

## Accuracy on the held-out test split

| Router | Accuracy | Macro-F1 | Balanced accuracy | Hard F1 | Easy F1 | AUROC | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules: prompt-length heuristic | 0.485 | 0.471 | 0.484 | 0.558 | 0.384 | 0.4813 | 12.00 tokens |
| Baseline: hashed n-gram embedding + logistic regression | 0.603 | 0.531 | 0.531 | 0.715 | 0.346 | 0.5315 | 0.47 |
| Fine-tuned encoder: microsoft/deberta-v3-xsmall | 0.534 | 0.495 | 0.497 | 0.636 | 0.354 | 0.5028 | 0.67 |

Confusion matrices are in `evals/router_metrics.json`.

## Fine-tuning setup

- Base model: `microsoft/deberta-v3-xsmall` (70,830,722 parameters).
- Trainable: 7,246,466 parameters; 4 of 12 encoder layers plus pooler and classifier.
- Train examples: 1414 (validation 303, test 305).
- Epochs: 2, batch size: 8, max length: 96 tokens, learning rate: 2e-05, Torch threads: 1.
- Training time: 680.2 s on 2 logical CPUs.

| Epoch | Train loss | Validation accuracy | Validation macro-F1 | Validation AUROC | Seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6575 | 0.597 | 0.561 | 0.5742 | 303.8 |
| 2 | 0.6326 | 0.617 | 0.558 | 0.5874 | 376.2 |

## Routing overhead (local CPU, single process)

Measured on the held-out test prompts after warm-up. `decide` includes domain tagging.

| Router | Samples | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| Hashed embedding + logistic regression | 60 | 0.73 ms | 2.93 ms | 1.05 ms |
| Fine-tuned DeBERTa-v3-xsmall | 60 | 369.96 ms | 736.48 ms | 416.55 ms |

Latency note: Router.decide (complexity score + domain tag) on test prompts, single process, after warm-up. Includes Python overhead. CPU-only cloud VM; see environment.cpu_count.
