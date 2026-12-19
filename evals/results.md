# Evaluation results

Generated: 2026-12-19T15:16:52Z

## Summary

| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 54.5 | 246.91 | 250.46 | n/a | n/a | 120/120 (100.0%) | $0.082240 | baseline |
| Routed | 51.3 | 247.49 | 249.83 | 0.722 / 1.328 | 0.0% (0/120) | 92/120 (76.7%) | $0.064868 | saves $0.017372 (21.1%) |
| Routed + cache | 51.3 | 248.14 | 255.88 | 1.272 / 4.682 | 16.7% (20/120) | 92/120 (76.7%) | $0.053346 | saves $0.028894 (35.1%) |

## Run configuration

- Prompts: 120 requests: 100 base prompts + 20 near-duplicate rewrites across 20 cache groups (16.7% repeat requests).
- Quality scorer: offline proxy scorer (not a correctness measure).
- Provider: mock/offline. Health: `models={'auto': 'auto', 'small': 'mock-small', 'strong': 'mock-strong'}`, latency settings on mock = {'small': 60.0, 'strong': 240.0} ms.
- Router: `baseline`, threshold 0.47, small model `mock-small`, strong model `mock-strong`.
- Cache: hashed lexical embedding, threshold 0.86, TTL 3600s, capacity 512. Bypassed for Routed; cleared before Routed + cache.
- Estimated prices: mock-small: $0.15/$0.60 per 1M in/out, mock-strong: $2.50/$10.00 per 1M in/out.

## Reading these numbers

- Quality is the mean answer score over all prompts, judged by the same scorer for every strategy. With the offline proxy, the score rewards reference overlap, structure and relevance, not factual truth.
- Cache hit rate depends on the prompt mix. This set deliberately contains 20 near-duplicate rewrites (16.7% of requests). A workload with fewer repeats gets fewer hits.
- Mock provider latency is simulated by configuration (`MOCK_SMALL_LATENCY_MS`, `MOCK_STRONG_LATENCY_MS`). Latency includes the full local HTTP round trip. Real provider latency will differ.
- Cost is estimated from token counts and configured prices, not from a provider invoice.
- The `Routed` run uses header `x-router-cache: off`; the `Routed + cache` run starts with an empty cache.

