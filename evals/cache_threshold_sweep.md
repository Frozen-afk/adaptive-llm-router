# Cache threshold sweep

Generated: 2026-12-20T17:40:53Z

- Embedder: `onnx`. Router backend: `onnx`. Spawned offline mock provider with 0 ms simulated latency.
- Each row is one routed+cache pass over the eval prompts with a fresh cache.
- Hard-negative false hits and base-request hits should stay at 0. Paraphrase hits are true paraphrases that are safe to serve from cache.

| Threshold | Near-duplicate hits | Paraphrase hits | Hard-negative false hits | Base hits | Expected-hit rate | Cache hit rate | Latency p50 / p95 (ms) | Quality | Cost (USD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 21/21 | 7/10 | 0/10 | 4 | 90.3% | 21.7% | 22.06 / 29.73 | 41.9 | $0.002234 |
| 0.65 | 21/21 | 9/10 | 0/10 | 1 | 96.8% | 19.9% | 20.30 / 28.39 | 41.9 | $0.002289 |
| 0.70 | 21/21 | 8/10 | 0/10 | 1 | 93.5% | 18.6% | 20.48 / 30.64 | 42.3 | $0.002326 |
| 0.75 | 21/21 | 7/10 | 0/10 | 1 | 90.3% | 18.0% | 18.80 / 32.37 | 42.4 | $0.002346 |
| 0.78 | 21/21 | 7/10 | 0/10 | 0 | 90.3% | 17.4% | 19.14 / 30.17 | 42.1 | $0.002361 |
| 0.80 | 21/21 | 6/10 | 0/10 | 0 | 87.1% | 16.8% | 19.92 / 30.71 | 42.2 | $0.002378 |
| 0.82 | 21/21 | 5/10 | 0/10 | 0 | 83.9% | 16.2% | 20.63 / 28.55 | 42.3 | $0.002396 |
| 0.85 | 21/21 | 2/10 | 0/10 | 0 | 74.2% | 14.3% | 21.50 / 30.16 | 42.1 | $0.002446 |
| 0.86 | 21/21 | 2/10 | 0/10 | 0 | 74.2% | 14.3% | 22.09 / 33.69 | 42.1 | $0.002446 |
| 0.90 | 21/21 | 0/10 | 0/10 | 0 | 67.7% | 13.0% | 24.08 / 32.61 | 42.1 | $0.002481 |

