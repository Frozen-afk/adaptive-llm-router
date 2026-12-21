# Cache threshold sweep

Generated: 2026-12-21T04:33:23Z

- Embedder: `onnx`. Router backend: `onnx`. Spawned offline mock provider with 0 ms simulated latency.
- Each row is one routed+cache pass over the eval prompts with a fresh cache.
- Hard-negative false hits and base-request hits should stay at 0. Paraphrase hits are true paraphrases that are safe to serve from cache.

| Threshold | Near-duplicate hits | Paraphrase hits | Hard-negative false hits | Base hits | Expected-hit rate | Cache hit rate | Latency p50 / p95 (ms) | Quality | Cost (USD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 21/21 | 7/10 | 0/10 | 4 | 90.3% | 21.7% | 33.50 / 52.32 | 41.9 | $0.002234 |
| 0.65 | 21/21 | 9/10 | 0/10 | 1 | 96.8% | 19.9% | 36.71 / 60.56 | 41.9 | $0.002289 |
| 0.70 | 21/21 | 8/10 | 0/10 | 1 | 93.5% | 18.6% | 32.54 / 58.01 | 42.3 | $0.002326 |
| 0.75 | 21/21 | 7/10 | 0/10 | 1 | 90.3% | 18.0% | 32.68 / 54.58 | 42.4 | $0.002346 |
| 0.78 | 21/21 | 7/10 | 0/10 | 0 | 90.3% | 17.4% | 32.36 / 51.62 | 42.1 | $0.002361 |
| 0.80 | 21/21 | 6/10 | 0/10 | 0 | 87.1% | 16.8% | 31.24 / 47.49 | 42.2 | $0.002378 |
| 0.82 | 21/21 | 5/10 | 0/10 | 0 | 83.9% | 16.2% | 30.82 / 50.06 | 42.3 | $0.002396 |
| 0.85 | 21/21 | 2/10 | 0/10 | 0 | 74.2% | 14.3% | 29.92 / 46.81 | 42.1 | $0.002446 |
| 0.86 | 21/21 | 2/10 | 0/10 | 0 | 74.2% | 14.3% | 30.92 / 56.33 | 42.1 | $0.002446 |
| 0.90 | 21/21 | 0/10 | 0/10 | 0 | 67.7% | 13.0% | 30.19 / 59.83 | 42.1 | $0.002481 |

