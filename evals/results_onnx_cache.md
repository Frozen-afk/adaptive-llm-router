# Evaluation results

Generated: 2026-12-21T04:29:04Z

## Summary

| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | False-hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 56.5 | 248.08 | 249.50 | n/a | n/a | n/a | 161/161 (100.0%) | $0.109887 | baseline |
| Routed | 42.1 | 92.76 | 106.95 | 24.671 / 38.758 | 0.0% (0/161) | n/a | 0/161 (0.0%) | $0.002831 | saves $0.107056 (97.4%) |
| Routed + cache | 42.1 | 104.72 | 126.16 | 35.176 / 57.579 | 17.4% (28/161) | 0.0% (0/10) | 0/161 (0.0%) | $0.002361 | saves $0.107527 (97.9%) |

## Run configuration

- Prompts: 161 requests: 120 base prompts + 21 near-duplicate rewrites + 10 true semantic paraphrases + 10 hard-negative probes across 40 cache groups (19.3% repeat requests; hard negatives are expected misses).
- Quality scorer: offline proxy scorer (not a correctness measure).
- Provider: mock/offline. Health: `models={'auto': 'auto', 'small': 'mock-small', 'strong': 'mock-strong'}`, latency settings on mock = {'small': 60.0, 'strong': 240.0} ms.
- Router: `onnx`, threshold 0.6311, small model `mock-small`, strong model `mock-strong`.
- Cache: `onnx` embedder (384 dims), threshold 0.78, TTL 3600s, capacity 512. Bypassed for Routed; cleared before Routed + cache.
- Estimated prices: mock-small: $0.15/$0.60 per 1M in/out, mock-strong: $2.50/$10.00 per 1M in/out.

## Cache hit rate and false-hit rate

| Probe type | Expected | Attempts | Hits | Rate |
|---|---|---:|---:|---:|
| Near-duplicate rewrites | hit | 21 | 21 | 100.0% |
| True semantic paraphrases | hit | 10 | 7 | 70.0% |
| Hard negatives | miss | 10 | 0 false hits | 0.0% false-hit rate |

Expected-hit probes: 28/31 (90.3%). Base requests that hit an existing entry: 0/40.

Hard negatives by kind (false hits / attempts): entity_swap_lowercase 0/1, negation 0/1, number_swap 0/1, object_swap_lowercase 0/1, prior_turn_context 0/1, proper_noun_sentence_start 0/1, short_entity_swap_lowercase 0/1, system_prompt 0/1, task_verb_swap 0/1, verb_swap 0/1.

## Cost-quality Pareto curve

Router threshold sweep from 0.1 to 0.9. `*` marks a Pareto-efficient point for that strategy (no other measured threshold has both lower or equal cost and higher or equal quality).

Spawned mock server with simulated provider delay set to 0 ms; quality, tokens, cost and cache behaviour are unchanged.

| Threshold | Routed quality | Routed cost (USD) | Routed strong calls | Routed + cache quality | Routed + cache cost (USD) | Routed + cache strong calls | Routed + cache hit rate | Routed + cache false-hit rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 56.5* | $0.109887 | 161/161 (100.0%) | 56.2* | $0.090832 | 133/161 (82.6%) | 17.4% | 0.0% |
| 0.2 | 56.5 | $0.109887 | 161/161 (100.0%) | 56.2 | $0.090832 | 133/161 (82.6%) | 17.4% | 0.0% |
| 0.3 | 56.5 | $0.109887 | 161/161 (100.0%) | 56.2 | $0.090832 | 133/161 (82.6%) | 17.4% | 0.0% |
| 0.4 | 56.5 | $0.109887 | 161/161 (100.0%) | 56.2 | $0.090832 | 133/161 (82.6%) | 17.4% | 0.0% |
| 0.5 | 42.1* | $0.002831 | 0/161 (0.0%) | 42.1* | $0.002361 | 0/161 (0.0%) | 17.4% | 0.0% |
| 0.6 | 42.1 | $0.002831 | 0/161 (0.0%) | 42.1 | $0.002361 | 0/161 (0.0%) | 17.4% | 0.0% |
| 0.7 | 42.1 | $0.002831 | 0/161 (0.0%) | 42.1 | $0.002361 | 0/161 (0.0%) | 17.4% | 0.0% |
| 0.8 | 42.1 | $0.002831 | 0/161 (0.0%) | 42.1 | $0.002361 | 0/161 (0.0%) | 17.4% | 0.0% |
| 0.9 | 42.1 | $0.002831 | 0/161 (0.0%) | 42.1 | $0.002361 | 0/161 (0.0%) | 17.4% | 0.0% |

## Reading these numbers

- Quality is the mean answer score over all prompts, judged by the same scorer for every strategy. With the offline proxy, the score rewards reference overlap, structure and relevance, not factual truth.
- The prompt mix contains 21 near-duplicate rewrites, 10 true semantic paraphrases and 10 hard-negative probes (19.3% expected-hit repeats). A workload with fewer repeats gets fewer hits.
- Near-duplicate rewrites share almost all words and should hit. True semantic paraphrases use different words: the default hashed lexical embedder can miss them while an optional ONNX sentence embedder may match them. Hard negatives differ by an entity, object, verb, number, negation, system prompt or earlier turn and must not hit.
- Mock provider latency is simulated by configuration (`MOCK_SMALL_LATENCY_MS`, `MOCK_STRONG_LATENCY_MS`). Latency includes the full local HTTP round trip. Real provider latency will differ.
- Cost is estimated from token counts and configured prices, not from a provider invoice.
- The `Routed` run uses header `x-router-cache: off`; the `Routed + cache` run starts with an empty cache.
- Strong-model calls count provider calls only; cache hits are excluded even when the cached answer came from the strong model.

