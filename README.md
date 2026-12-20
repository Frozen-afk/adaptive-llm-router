# Adaptive LLM Router and Semantic Cache

**One-line pitch:** An OpenAI-compatible proxy that routes prompts by predicted difficulty, serves near-duplicate prompts from a guarded semantic cache, streams answers over SSE, and logs latency, tokens and estimated cost for every request.

The demo runs with **no API keys**: a deterministic mock provider makes the proxy, dashboard, tests and evals usable offline. Real OpenAI-compatible endpoints and local models are wired in through environment variables. Optional ONNX and Redis paths stay optional; the hashed embedder and in-memory cache remain the defaults.

**Try it locally in one command** (after the quick start below): open <http://localhost:8000> for the clickable demo, `/dashboard` for cost and routing metrics, and `/docs` for the OpenAPI page. A Render blueprint (`render.yaml`) and `Dockerfile` are included for a public live demo; see [Deploy a live demo](#deploy-a-live-demo).

---

## Measured results

All numbers on this page were measured on 2026-12-20 on a CPU-only shared Linux VM with **4 logical CPUs and 8 GB RAM**, Python 3.12.3. Latency varies between runs on a shared VM. Raw artifacts: [`evals/results.md`](evals/results.md), [`evals/results.json`](evals/results.json), [`evals/results_onnx_cache.md`](evals/results_onnx_cache.md), [`evals/results_onnx_cache.json`](evals/results_onnx_cache.json), [`evals/cache_threshold_sweep.md`](evals/cache_threshold_sweep.md), [`evals/router_results.md`](evals/router_results.md), [`evals/router_metrics.json`](evals/router_metrics.json).

### Request strategies (offline mock, 161 prompts, default hash cache)

| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | False-hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 56.5 | 245.37 | 248.31 | n/a | n/a | n/a | 161/161 (100.0%) | $0.109887 | baseline |
| Routed | 54.2 | 246.60 | 251.30 | 1.115 / 2.203 | 0.0% (0/161) | n/a | 133/161 (82.6%) | $0.092409 | saves $0.017479 (15.9%) |
| Routed + cache | 54.2 | 249.84 | 258.25 | 2.469 / 6.576 | 13.0% (21/161) | 0.0% (0/10) | 117/161 (72.7%) | $0.081099 | saves $0.028788 (26.2%) |

**Read these conditions before quoting the table:**

- **Router:** the hashed-embedding baseline router, with its validation-tuned threshold of 0.49. This is the default router used by the live demo. The fine-tuned encoders scored lower on this test split and ran slower (see below).
- **Prompt set:** 161 requests = 120 base prompts + 21 near-duplicate rewrites + 10 true semantic paraphrases + 10 hard-negative probes, across 40 cache groups. **19.3% of requests (31/161) are expected-hit repeats**; the 10 hard negatives are expected misses. A real workload with fewer repeats gets fewer cache hits.
- **Latency is simulated.** The mock provider sleeps 60 ms for the small model and 240 ms for the strong model. Latency includes the full local HTTP round trip. Because 82.6% of prompts route to the strong model, the routed median is close to the strong-model latency. Real provider latency will differ.
- **Quality is an offline proxy score, not correctness.** It awards points for overlap with reference key points (50%), prompt-term relevance (20%), answer structure (20%) and length (10%), plus a small capped reference-overlap term. Answers come from deterministic mock templates. Use a real provider and an LLM judge (below) for real quality claims.
- **Cost is an estimate.** The mock provider estimates tokens as about four characters per token; prices are assumed values in [`config/prices.json`](config/prices.json): `mock-small` $0.15 input / $0.60 output per 1M tokens, `mock-strong` $2.50 / $10.00 per 1M tokens. These are not provider invoices.
- The `Routed` run used `x-router-cache: off`; the `Routed + cache` run started with an empty cache.

What the table says: routing cut estimated cost by 15.9% while sending 82.6% of prompts to the strong model. Adding the default hash cache reached 26.2% savings on this repeat-heavy mix. The offline proxy score dropped 2.3 points from always-frontier to routed. The cache caught 21 of 21 near-duplicates but none of the 10 open paraphrases; it raised no false hits on the 10 hard negatives and no base request hit an earlier entry.

### Cache safety and optional ONNX embedder (161 prompts)

`CACHE_EMBEDDER=onnx` uses a local quantized `Xenova/all-MiniLM-L6-v2` model (384 dimensions). Weights are not committed. The hash run uses threshold 0.86; the ONNX run uses threshold 0.78, chosen from the sweep below. Both use the same prompt order:

| Probe type | Expected | Hash hits | ONNX hits (threshold 0.78) |
|---|---|---:|---:|
| Near-duplicate rewrites | hit | 21/21 (100.0%) | 21/21 (100.0%) |
| True semantic paraphrases | hit | 0/10 (0.0%) | 7/10 (70.0%) |
| Hard negatives | miss | 0/10 false hits (0.0%) | 0/10 false hits (0.0%) |
| Base requests hitting an earlier entry | none | 0/40 | 0/40 |
| All expected-hit probes | hit | 21/31 (67.7%) | 28/31 (90.3%) |

Hard-negative kinds are one probe each: lowercase entity swap (italy/greece), lowercase object swap (csv/yaml), verb swap, number swap, negation, proper noun at sentence start, different system prompt, prior-turn context, task-verb swap (compare/explain), and short lowercase entity swap (spain/portugal).

| ONNX cache run (threshold 0.78) | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 56.5 | 246.07 | 250.84 | n/a | n/a | 161/161 (100.0%) | $0.109887 | baseline |
| Routed | 54.2 | 251.02 | 268.15 | 1.543 / 4.043 | 0.0% (0/161) | 133/161 (82.6%) | $0.092409 | saves $0.017479 (15.9%) |
| Routed + cache | 53.8 | 263.33 | 295.09 | 9.252 / 24.681 | 17.4% (28/161) | 110/161 (68.3%) | $0.076597 | saves $0.033291 (30.3%) |

The optional embedder caught 7 of the 10 true paraphrases at threshold 0.78, stayed safe on all 10 hard negatives and all 40 base requests, and raised routing/cache p50 from 1.54 ms to 9.25 ms on this CPU. The default remains `hash`.

#### ONNX cache threshold sweep

Run with `evals/sweep_cache_threshold.py` on a spawned offline mock with 0 ms provider delay, one fresh cache per threshold. Full table: [`evals/cache_threshold_sweep.md`](evals/cache_threshold_sweep.md).

| Threshold | Near-duplicate hits | Paraphrase hits | Hard-negative false hits | Base hits | Expected-hit rate | Latency p50 / p95 (ms) | Quality | Cost (USD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 21/21 | 7/10 | 0/10 | 4 | 90.3% | 16.95 / 34.65 | 53.8 | $0.072955 |
| 0.65 | 21/21 | 9/10 | 0/10 | 1 | 96.8% | 15.73 / 28.67 | 53.4 | $0.073957 |
| 0.70 | 21/21 | 8/10 | 0/10 | 1 | 93.5% | 17.54 / 47.60 | 53.9 | $0.075414 |
| 0.75 | 21/21 | 7/10 | 0/10 | 1 | 90.3% | 15.73 / 31.58 | 54.0 | $0.076087 |
| **0.78** | **21/21** | **7/10** | **0/10** | **0** | **90.3%** | **13.64 / 25.02** | **53.8** | **$0.076597** |
| 0.80 | 21/21 | 6/10 | 0/10 | 0 | 87.1% | 12.63 / 22.28 | 53.9 | $0.077372 |
| 0.82 | 21/21 | 5/10 | 0/10 | 0 | 83.9% | 12.37 / 19.21 | 54.0 | $0.078019 |
| 0.85 | 21/21 | 2/10 | 0/10 | 0 | 74.2% | 10.67 / 17.46 | 54.0 | $0.079819 |
| 0.86 | 21/21 | 2/10 | 0/10 | 0 | 74.2% | 13.49 / 21.07 | 54.0 | $0.079819 |
| 0.90 | 21/21 | 0/10 | 0/10 | 0 | 67.7% | 11.19 / 15.58 | 54.2 | $0.081099 |

0.78 is the lowest measured threshold with zero hard-negative false hits and zero base-request hits. At 0.65 the embedder catches 9/10 paraphrases, but one base request hits an earlier entry. Latency values vary between runs on the shared VM.

### Cost-quality Pareto curve (router threshold 0.1 to 0.9)

Sweep run on a spawned mock server with simulated provider delay set to 0 ms; quality, tokens, cost and cache behavior are unchanged. All thresholds had a 0.0% false-hit rate (0/10) on the routed+cache pass. `Pareto` marks points not dominated by another measured threshold; duplicate rows (0.2-0.4 and 0.7-0.9) are collapsed to the first threshold with the same cost and quality.

| Threshold | Routed quality | Routed strong calls | Routed cost (USD) | +cache quality | +cache strong calls | +cache cost (USD) | +cache hit rate | Pareto |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.1 | 56.5 | 161/161 | $0.109887 | 56.5 | 140/161 | $0.095335 | 13.0% | yes |
| 0.2 | 56.5 | 161/161 | $0.109887 | 56.5 | 140/161 | $0.095335 | 13.0% | no (duplicate) |
| 0.3 | 56.5 | 161/161 | $0.109887 | 56.5 | 140/161 | $0.095335 | 13.0% | no (duplicate) |
| 0.4 | 56.5 | 161/161 | $0.109887 | 56.5 | 140/161 | $0.095335 | 13.0% | no (duplicate) |
| 0.5 | 44.6 | 25/161 | $0.022948 | 44.6 | 19/161 | $0.017922 | 13.0% | yes |
| 0.6 | 42.1 | 0/161 | $0.002831 | 42.1 | 0/161 | $0.002481 | 13.0% | yes |
| 0.7 | 42.1 | 0/161 | $0.002831 | 42.1 | 0/161 | $0.002481 | 13.0% | no (duplicate) |
| 0.8 | 42.1 | 0/161 | $0.002831 | 42.1 | 0/161 | $0.002481 | 13.0% | no (duplicate) |
| 0.9 | 42.1 | 0/161 | $0.002831 | 42.1 | 0/161 | $0.002481 | 13.0% | no (duplicate) |

The curve shows the trade-off directly: raising the threshold sends fewer prompts to the strong model and lowers cost, but offline quality also falls. The default artifact threshold (0.49) sits near the 0.5 row.

### Router accuracy vs baselines (held-out test split, n = 745)

| Router | Accuracy | Macro-F1 | Balanced accuracy | AUROC | Routing p50 / p95 (ms) | 25 ms p50 target? |
|---|---:|---:|---:|---:|---:|---|
| Rule: prompt-length heuristic (threshold 10.0 tokens) | 0.549 | 0.495 | 0.507 | 0.5140 | not measured | n/a |
| Baseline: hashed n-gram embedding + logistic regression (threshold 0.49) | **0.705** | **0.499** | **0.520** | **0.5123** | **1.19 / 7.41** | **yes** |
| Fine-tuned encoder: `microsoft/deberta-v3-xsmall` (threshold 0.50) | 0.668 | 0.488 | 0.501 | 0.4971 | 88.73 / 278.99 | no |
| ONNX Runtime encoder, dynamic INT8 (threshold 0.50) | 0.676 | 0.477 | 0.497 | 0.5000 | 17.42 / 92.14 | p50 yes, p95 no |

- Labels are weak proxies from LMSYS Chatbot Arena outcomes, not human difficulty ratings. The baseline and encoders use the same 3,465 train / 742 validation / 745 test split (natural stratified 70/15/15, seed 42). Test hard:easy ratio is 2.725.
- The baseline logistic regression was selected from a regularisation grid (`alpha` 0.5, 2, 10, 50, 200) by validation AUROC (then validation macro-F1, then mean 5-fold CV AUROC on train). Alpha 200 was selected; validation AUROC 0.5526, test AUROC 0.5123, CV AUROC 0.5411 +/- 0.0096 (5 folds). The sweep did not produce a meaningful AUROC gain: the test AUROC stays near chance. The test split was not used for selection.
- Routing latency is the median/p95 of `Router.decide` including domain tagging, measured over 60 test prompts after warm-up with 4 Torch threads. The 70.8M-parameter encoder was fine-tuned on the last 2 of 12 encoder layers (3.70M trainable parameters), max length 128 with head+tail truncation, 1 epoch, batch size 16, 767.6 s on 4 logical CPUs. This is a reduced configuration: the original 2-epoch / 4-layer / max-length-256 run was too slow on this shared VM (about 8 s per step, projected over 1 hour) and was stopped. Full tables, epoch history and the ONNX export record are in [`evals/router_results.md`](evals/router_results.md) and [`evals/router_metrics.json`](evals/router_metrics.json).
- **The fine-tuned encoder still did not beat the baseline on accuracy, macro-F1, balanced accuracy or AUROC, and the PyTorch path missed the 25 ms p50 target.** The ONNX INT8 path reaches a 17.42 ms p50 (mean 24.74 ms) but misses the 25 ms p95 target (92.14 ms) and is about 15x slower than the baseline at p50 (about 12x at p95). The default stays `baseline`. ONNX weights are 87.4 MB INT8 vs 284.3 MB float32.

---

## Architecture

```text
 Client / OpenAI SDK
        |
        |  POST /v1/chat/completions   { "model": "auto", "messages": [...], "stream": true|false }
        v
 +-----------------------------------------------------------------------+
 | FastAPI proxy (router/app.py -> router/service.py)                    |
 |   body-size limit (413) | optional admin key on /stats and /admin/*   |
 |                                                                       |
 |   model != "auto" ?                                                   |
 |        yes -> Provider passthrough (no routing, no cache, optional SSE)|
 |        no  ->                                                         |
 |          1. Semantic cache lookup (memory or Redis)                  |
 |             hash_embed(all messages) or optional ONNX sentence model  |
 |             guard: numbers + negations + case-folded content tokens   |
 |             hit  -> stored answer, cost $0, SSE or JSON, log at end   |
 |             miss ->                                                   |
 |          2. Complexity router                                         |
 |             baseline: hashed features -> logistic regression          |
 |             or encoder: DeBERTa-v3-xsmall (PyTorch or ONNX INT8)      |
 |             + rule-based domain tag; hard p >= threshold -> strong    |
 |          3. Provider call (retry 429/5xx with jitter; optional tier   |
 |             fallback; OpenAI stream or mock stream)                   |
 |             MockProvider (deterministic, offline, simulated delay)    |
 |             or OpenAICompatibleProvider (small / strong endpoints)    |
 |          4. Store assembled answer in cache at stream end             |
 |          5. Cost estimate, response / final SSE chunk with `router`,  |
 |             SQLite log                                                |
 +-----------------------------------------------------------------------+
        |                                      |
        |  OpenAI-shaped completion + extra    |  GET /stats (optional key)
        |  `router` field + x-router-* headers v
        |                              SQLite request log
        |                                      |
        v                                      v
   Client / OpenAI SDK                 /dashboard  (cards, charts, recent requests)
                                       /            (one-click sample prompts)
```

### How the cache decides a hit

1. **Embed:** the default is signed feature hashing over word unigrams, word bigrams and character 4-grams (512 dimensions) into a unit vector. Text is lowercased, contractions expanded and simple plurals normalised first. This is a *lexical* embedding. With `CACHE_EMBEDDER=onnx`, a local mean-pooled sentence encoder (384 dimensions) is used instead.
2. **Scope:** the cache namespace is `requested_model|small=<SMALL_MODEL>|strong=<STRONG_MODEL>|embedder=<name>|router=<backend>|threshold=<effective threshold>`, so a shared cache cannot serve answers cached under different active models, a different embedder, a different router backend or a different per-request threshold. Within that namespace, lookups also require the same generation parameters (temperature, top-p, max tokens, stop, seed, response format, etc.) and compatible guard anchors. Explicit model requests bypass the cache.
3. **Guard:** `cache_guard_messages` extracts numbers, negations and content tokens from **all messages** (system and earlier turns included). The guard is case-folded, so "What is the capital of France?" and "what is the capital of france?" match. Content tokens keep task verbs such as compare, explain, define, summarize, write and solve, so swapping one task verb or one entity is a different guard. Hyphenated compounds and their closed form share a guard token (trade-offs / tradeoffs). In strict mode (default hash embedder), all sets must match. In semantic mode (ONNX embedder), numbers and negations must match; a one-for-one content-token swap is always blocked; a content set that is a subset with one or two added words is blocked; and small content changes (at most two tokens on each side) are blocked when the lexical hash cosine is at least 0.55. Other wording changes rely on the neural vector. Input to the guard and difficulty features is truncated at 8,000 characters.
4. **Match:** the best cosine similarity at or above `CACHE_THRESHOLD` (default 0.86) is a hit. Hits are free, update LRU order, and report `cache_hit`, `cache_similarity` and `cache_age_seconds` in the response / final SSE chunk. Entries are stored as unit vectors and matched with a dot product inside guard-scoped buckets.
5. **Store / evict:** a near-duplicate above the threshold replaces its old entry; expired entries are dropped lazily; when full, the least recently used entry is evicted (`CACHE_MAX_ENTRIES`, default 512). The default backend is Python memory; `CACHE_BACKEND=redis` stores the same structures under a key prefix in Redis for multiple workers.

### How the router decides

- **Baseline (default in the demo):** 2,048 hashed n-gram features plus six length/format features (log token count, capped token count, question marks, code fence, digit ratio, newlines), followed by a logistic regression trained in `scripts/train_router.py` with scikit-learn and exported to JSON. Runtime inference is plain Python (`weights · features + bias`) so the proxy needs no NumPy or scikit-learn.
- **Fine-tuned encoders:** `microsoft/deberta-v3-xsmall` sequence classifier. The runtime loads it from `artifacts/router_deberta/` and uses the saved float32 weights, the trained `max_length` (128 in the shipped run) and head+tail truncation. The ONNX backend loads `model_int8.onnx` (or `model.onnx`) through ONNX Runtime. `ROUTER_BACKEND=auto` tries ONNX, then the PyTorch encoder, then the baseline; explicit `transformer` or `onnx` requires that artifact and its optional packages.
- **Domain tags:** rule-based keyword scores into `coding`, `math`, `writing`, `reasoning`, `factual` or `general`. LMSYS has no domain labels, so domains are not learned and do not affect routing.
- **Threshold:** if `ROUTER_THRESHOLD` is unset, the router uses the threshold stored in the loaded artifact (tuned on validation by macro-F1). Setting the environment variable overrides it. The eval harness can also pass an internal `x-router-threshold` header for sweeps.

---

## Quick start (offline, no keys)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt          # fastapi, uvicorn, httpx, pytest, openai client for tests
ROUTER_BACKEND=baseline python -m router     # http://localhost:8000
```

Open:

- <http://localhost:8000> — live demo with one-click sample prompts
- <http://localhost:8000/dashboard> — requests, cost saved, cache hit rate, routing latency
- <http://localhost:8000/docs> — OpenAPI UI (FastAPI default)
- <http://localhost:8000/health> — current provider, router and cache state

`ROUTER_BACKEND=baseline` keeps startup fast even if you trained the encoder. On a fresh clone, `auto` also falls back to the baseline because encoder artifacts are not committed.

### Use it from the OpenAI Python client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

first = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(first.choices[0].message.content)
print(first.usage.total_tokens)
print(getattr(first, "router", None))   # cache_hit, routed_model, difficulty, domain, routing_ms, costs, fallback

second = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "What's the capital city of France?"}],
)
print(second.router["cache_hit"], second.router["cache_similarity"])

# Streaming: content arrives as SSE chunks; the last chunk carries usage and router metadata.
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

Or with `curl`:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is the capital of France?"}]}'

# Streaming
curl -N -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Send the same (or a close paraphrase) again and the `router.cache_hit` field becomes `true`, `estimated_cost_usd` becomes `0.0`, and `cost_saved_usd` is reported.

### API surface

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completion. `model: "auto"` routes and caches; any explicit model passes through. Supports `stream: true` (SSE). |
| `GET /v1/models` | Lists the auto alias plus the configured small and strong models. |
| `GET /health` | Provider mode, router backend, cache backend/embedder flag, model names. |
| `GET /stats` | Dashboard summary from SQLite plus live cache and router state. Optional admin key. |
| `POST /admin/cache/clear` | Clears the active cache (memory or Redis). Optional admin key. |
| `GET /` and `GET /dashboard` | Static demo and dashboard pages. |

Response headers on completions: `x-router-cache` (`HIT`, `MISS`, `BYPASS`), `x-router-route` (`cache`, `small`, `strong`, `passthrough`), `x-router-model`, `x-router-routing-ms`, `x-router-latency-ms` (non-streaming), and `x-router-fallback-from` when a tier fallback happened.

The non-streaming response body is a normal chat completion plus a top-level `router` object:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "mock-small",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris is the capital of France."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 13, "completion_tokens": 8, "total_tokens": 21},
  "router": {
    "cache_hit": false,
    "cache_similarity": null,
    "cache_age_seconds": null,
    "route": "small",
    "routed_model": "mock-small",
    "router_backend": "baseline",
    "threshold": 0.49,
    "hard_probability": 0.436,
    "difficulty": "simple",
    "domain": "factual",
    "domain_confidence": 1.0,
    "routing_ms": 1.28,
    "estimated_cost_usd": 0.00000675,
    "always_frontier_cost_usd": 0.0001125,
    "cost_saved_usd": 0.00010575,
    "provider": "mock",
    "fallback_used": false,
    "fallback_from_model": null
  }
}
```

Numbers in the example vary per request. Usage and cost fields on a cache hit reflect the cached answer's original token counts; the actual request cost is `0.0`.

**Streaming format:** `Content-Type: text/event-stream`. Chunks are standard `chat.completion.chunk` objects: a role chunk, content delta chunks, then one final chunk with `finish_reason`, `usage`, and the same `router` object, followed by `data: [DONE]`. Routing and cache lookup happen before the first chunk; the assembled answer is cached and logged only after the stream completes. A stream error after headers are sent is emitted as an SSE `{"error": ...}` event followed by `[DONE]`. If the upstream omits usage, token counts are estimated.

### Request rules and limits

- `model` is required. Use the `AUTO_MODEL` value (default `auto`) to route and cache. Any other model name is a passthrough call: no routing, no cache lookup, no cache store (`x-router-cache: BYPASS`).
- `x-router-cache: off` on an `auto` request skips cache lookup and store but still routes. This is what the eval harness uses for the `Routed` strategy.
- `stream` may be `true` or `false`; non-boolean values return HTTP 400. `tools`/`functions` and `n != 1` return HTTP 400 with an OpenAI-style `error` object. Message `content` may be a string or a list of text parts.
- Request bodies above `MAX_REQUEST_BYTES` (default 1 MiB) return HTTP 413 with an OpenAI-style error, including streaming requests.
- Cache hits require the same namespace (requested alias, active model IDs, embedder, router backend and effective threshold), the same generation parameters and compatible guard tokens. Change `temperature`, the system message, an entity/number or a task verb, and the request misses.
- When `ADMIN_API_KEY` is set, `/stats` and `/admin/*` require `X-Admin-Key: <key>` or `Authorization: Bearer <key>` (constant-time compare); wrong or missing keys return HTTP 401. `/health`, `/v1/*` and the static pages stay open. When unset, the demo endpoints stay open.
- The per-request `x-router-threshold` header is gated. With `ALLOW_THRESHOLD_HEADER` unset it is allowed only when `ADMIN_API_KEY` is also unset; when `ADMIN_API_KEY` is set, the request must also pass admin auth. `ALLOW_THRESHOLD_HEADER=true` always allows it; `false` requires admin auth (or rejects it when no admin key is set). Blocked requests return HTTP 403.
- `MAX_REQUEST_BYTES=0` disables the body-size limit. Negative values fail at settings load.

---

## Configuration

Copy `.env.example` if useful; the app reads environment variables directly. Defaults are for the free offline demo.

| Variable | Default | Notes |
|---|---|---|
| `PROVIDER` | `mock` | `mock` or `openai` (any OpenAI-compatible endpoint). |
| `AUTO_MODEL` / `SMALL_MODEL` / `STRONG_MODEL` | `auto` / `mock-small` / `mock-strong` | Set real model IDs when using a real provider. These IDs are part of the cache namespace. |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | OpenAI URL, empty | Default endpoint/key for both tiers. |
| `SMALL_BASE_URL`, `SMALL_API_KEY`, `STRONG_BASE_URL`, `STRONG_API_KEY` | empty | Optional per-tier overrides. A local small model can use its own base URL. |
| `UPSTREAM_MAX_RETRIES` | `2` | Extra attempts on HTTP 429/5xx or network errors (total attempts = retries + 1). Applies to streaming only before the first byte. |
| `UPSTREAM_RETRY_BASE_DELAY`, `UPSTREAM_RETRY_MAX_DELAY` | `0.25`, `2.0` | Exponential backoff base/cap in seconds, with full jitter in [0.5, 1.0]. |
| `TIER_FALLBACK_ENABLED` | `false` | On a retryable provider error for an `auto` request, try the other tier (small ↔ strong). |
| `ROUTER_BACKEND` | `auto` | `auto` = ONNX encoder if `artifacts/router_deberta/` has one, else PyTorch encoder, else baseline; or `baseline`, `transformer`, `onnx`. |
| `ROUTER_MODEL_DIR` | `artifacts/router_deberta` | Fine-tuned encoder directory (PyTorch and ONNX files). |
| `ROUTER_BASELINE_PATH` | `models/router_baseline.json` | Baseline classifier artifact. |
| `ROUTER_THRESHOLD` | unset | Optional override; unset uses the artifact's validation-tuned threshold. |
| `ROUTER_MAX_LENGTH` | unset | Optional override; unset uses the trained max length stored in metrics (128 in the shipped run). |
| `CACHE_ENABLED` | `true` | Set `false` to disable lookup and store. |
| `CACHE_THRESHOLD` | `0.86` | Cosine similarity threshold. The ONNX embedder sweep recommends `0.78`. |
| `CACHE_TTL_SECONDS` | `3600` | Entry lifetime. |
| `CACHE_MAX_ENTRIES` | `512` | LRU capacity. |
| `CACHE_EMBEDDING_DIM` | `512` | Hashed embedding width (hash embedder only). |
| `CACHE_EMBEDDER` | `hash` | `hash` (default, zero extra deps) or `onnx` (optional local sentence model). |
| `CACHE_ONNX_MODEL_DIR`, `CACHE_ONNX_MAX_LENGTH` | `artifacts/cache_onnx`, `256` | Optional ONNX cache embedder files (`tokenizer.json` and `model_quantized.onnx` or `model.onnx`). |
| `CACHE_BACKEND` | `memory` | `memory` (default) or `redis`. |
| `REDIS_URL`, `REDIS_KEY_PREFIX` | `redis://localhost:6379/0`, `llm_router:cache` | Redis connection and key prefix when `CACHE_BACKEND=redis`. |
| `ADMIN_API_KEY` | empty | Empty keeps `/stats` and `/admin/*` open. When set, require `X-Admin-Key` or `Authorization: Bearer`. |
| `ALLOW_THRESHOLD_HEADER` | unset | `x-router-threshold` gate. Unset = allowed only when no `ADMIN_API_KEY` is set (or with valid admin auth); `true` = always allowed; `false` = only with valid admin auth. |
| `MAX_REQUEST_BYTES` | `1048576` | Maximum request body size in bytes; larger bodies return HTTP 413. `0` disables the limit. |
| `STREAM_INCLUDE_USAGE` | `true` | Send `stream_options.include_usage=true` for OpenAI streaming. Set `false` for gateways that reject it. |
| `ONNX_INTRA_OP_THREADS` | `1` | ONNX Runtime intra-op threads for the optional ONNX router and cache embedder sessions. |
| `PRICING_PATH` | `config/prices.json` | USD per 1M input/output tokens, keyed by model name. Unknown models cost 0. |
| `MOCK_SMALL_LATENCY_MS`, `MOCK_STRONG_LATENCY_MS` | `60`, `240` | Simulated provider delay in mock mode. |
| `DB_PATH` | `data/router.db` | SQLite request log. |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Server bind settings. |
| `CORS_ORIGINS` | `*` | Comma-separated origins, or `*`. |

### Real providers, retries and tier fallback

```bash
# Strong + small from one OpenAI-compatible gateway
PROVIDER=openai \
OPENAI_BASE_URL=https://api.openai.com/v1 \
OPENAI_API_KEY=sk-... \
SMALL_MODEL=gpt-4o-mini \
STRONG_MODEL=gpt-4o \
ROUTER_BACKEND=baseline \
python -m router
```

```bash
# Small model served locally by Ollama, strong model from OpenAI
PROVIDER=openai \
OPENAI_BASE_URL=https://api.openai.com/v1 \
OPENAI_API_KEY=sk-... \
STRONG_MODEL=gpt-4o \
SMALL_BASE_URL=http://localhost:11434/v1 \
SMALL_API_KEY=ollama \
SMALL_MODEL=llama3.2:3b \
ROUTER_BACKEND=baseline \
python -m router
```

- For split endpoints, a routed call uses the small endpoint for `SMALL_MODEL` and the strong endpoint for `STRONG_MODEL`. Explicit-model passthrough calls also honor `SMALL_BASE_URL`/`STRONG_BASE_URL` when the model equals `SMALL_MODEL` or `STRONG_MODEL`; other model names use the default OpenAI base URL. With a single gateway the endpoints are the same.
- Retries run on HTTP 429, any 5xx, and network errors, with exponential backoff and jitter. Other 4xx responses fail immediately. After retries are exhausted, upstream errors return HTTP 502 with an OpenAI-style error body; streaming retries happen only before the first streamed byte, so already-sent content is never replayed.
- `TIER_FALLBACK_ENABLED=true` is optional and off by default. On a retryable provider error for an `auto` request, the service tries the other tier, reports the actual model/route, adds `x-router-fallback-from`, sets `router.fallback_used=true` and `router.fallback_from_model`, and logs `fallback_from` and the fallback counter in `/stats`. Explicit-model requests never fall back.
- **Update `config/prices.json` with the real model IDs and prices.** If a model name is missing, its estimated cost is 0. Real provider usage is used for tokens when present; streaming usage falls back to estimates when the upstream omits it.
- Do not commit keys. On Render, add them in the service's Environment settings.

### Optional ONNX paths (not committed, not default)

Install `requirements-onnx.txt` (adds `onnxruntime`, `numpy`, `tokenizers`).

**Router encoder ONNX INT8:**

```bash
python scripts/train_router.py                 # creates artifacts/router_deberta/ (needs requirements-train.txt)
python scripts/export_router_onnx.py           # writes model.onnx (284 MB) and model_int8.onnx (87 MB)
ROUTER_BACKEND=onnx python -m router           # or leave auto; auto picks model_int8.onnx first
```

Measured result: 17.42 ms p50 / 92.14 ms p95 on 4 vCPUs, accuracy 0.676, macro-F1 0.477, AUROC 0.500. It does not beat the baseline on accuracy, macro-F1/AUROC or latency and misses the p95 25 ms target, so baseline stays the default.

**Cache sentence embedder ONNX:**

Download `tokenizer.json` and `model_quantized.onnx` (or `model.onnx`) from `Xenova/all-MiniLM-L6-v2` on Hugging Face into `artifacts/cache_onnx/` (about 23 MB), then:

```bash
CACHE_EMBEDDER=onnx CACHE_ONNX_MODEL_DIR=artifacts/cache_onnx CACHE_THRESHOLD=0.78 python -m router
```

Measured result at threshold 0.78: 21/21 near-duplicates, 7/10 true paraphrases hit, 0/10 hard-negative false hits, 0/40 base hits, and routing/cache p50 rose from 1.54 ms to 9.25 ms. Threshold 0.86 with the same model catches 2/10 paraphrases with 0/10 false hits. The files are not shipped; the default stays `hash`.

### Optional Redis cache backend

Install `requirements-redis.txt` (adds the `redis` package) and run Redis:

```bash
CACHE_BACKEND=redis REDIS_URL=redis://localhost:6379/0 REDIS_KEY_PREFIX=llm_router:cache python -m router
```

The Redis backend stores JSON entries with a Redis TTL under `prefix:entry:*`, scope sets under `prefix:scope:*`, a sorted set for LRU recency under `prefix:lru`, a set of active scope keys under `prefix:scopes`, and counters under `prefix:stats`. Sorted sets and sets deduplicate concurrent hits, scope lookups use one `MGET`, expired keys are removed from both the LRU sorted set and the scope set, and `/stats` reads `ZCARD`/`SCARD` instead of running `SCAN`. Calling `clear` deletes all `prefix:*` keys. All cache operations use the same guard/namespace rules as the memory backend. Cache reads/writes are several Redis calls, not a transaction, so concurrent writers can at worst cause an extra miss. This backend is unit-tested with an in-memory fake Redis client; **no live Redis server was available in this environment**, so it has not been exercised against a real Redis instance here.

---

## Router training and dataset

Everything is reproduced by:

```bash
# CPU-only machine: install torch from the CPU index first (avoids a large CUDA wheel)
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
pip install -r requirements-train.txt

python scripts/train_router.py                         # downloads data if needed, trains baselines + encoder
python scripts/evaluate_router.py --latency-samples 60 # re-evaluates saved artifacts + routing latency
python scripts/export_router_onnx.py                   # optional ONNX FP32 + dynamic INT8 export
```

### Dataset loading and weak labels

- **Source:** `agie-ai/lmsys-chatbot_arena_conversations`, a public, non-gated mirror of `lmsys/chatbot_arena_conversations` on Hugging Face (33,000 rows). The script downloads the parquet file to `data/arena.parquet` if it is missing. The row data is gitignored; the eval scripts never download it again.
  - URL: `https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations/resolve/main/data/train-00000-of-00001-f4a410a7274a9509.parquet`
  - SHA-256 of the file used for the reported run: `c105c2abd35ca21257620b8fa7215e43d47cebd0bdfcd9c900b15508989fb76e`
- **Filters:** English, first turn (`turn == 1`), winner present (including `tie`; `tie (bothbad)` is dropped), exactly one side in the strong set `{gpt-4, claude-v1}`, prompt non-empty and at most 8,000 characters. This gives **5,457 eligible pairs**.
- **Label rule:** `hard = 1` only when the strong model won. `easy = 0` when the weak model won **or the outcome was a tie**. `tie (bothbad)` rows are dropped so an unusable pair is not counted as easy. Outcome counts: strong win 3,625; weak win 673; tie 654.
- **Deduplication:** prompts are grouped by lowercased, whitespace-normalised text. Groups with conflicting labels are dropped (113); duplicate rows are collapsed (218 removed). Result: **4,952 unique labeled prompts** (easy 1,327 / hard 3,625).
- **Split and balance:** natural stratified 70/15/15 split (seed 42) with **no test-time undersampling**: train 3,465 (928 easy / 2,537 hard), validation 742 (199 / 543), test 745 (200 / 545). The test hard:easy ratio is 2.725. Class imbalance is handled with class weights in the encoder loss and `class_weight="balanced"` in baseline logistic regression. The processed split is written to `data/processed/router_dataset.jsonl` (gitignored) for `scripts/evaluate_router.py`.
- Check the upstream dataset's terms before redistributing raw rows. Domain tags do not come from the dataset; they are rules in `router/domains.py`.

### Training details and artifacts

`scripts/train_router.py` writes:

- `models/router_baseline.json` — committed baseline artifact (hash dim 2048, 6 length features, weights, bias, validation-tuned threshold 0.49, selected alpha 200, metrics, training metadata). Fit time 0.445 s; feature extraction 5.791 s; alpha sweep with 5-fold CV 59.345 s. Validation AUROC 0.5526, validation macro-F1 0.5045; test AUROC 0.5123; CV AUROC 0.5411 +/- 0.0096. Runtime verification against scikit-learn differed by at most 4.1e-8 in probability.
- `artifacts/router_deberta/` — fine-tuned encoder saved in float32 plus tokenizer and `metrics.json` (gitignored, about 271 MB checkpoint). `scripts/export_router_onnx.py` adds `model.onnx` (284.3 MB), `model_int8.onnx` (87.4 MB) and `onnx_export.json`.
- `evals/router_metrics.json` and `evals/router_results.md` — dataset stats, metrics, epoch history, environment, ONNX and latency sections.

Shipped encoder run: `microsoft/deberta-v3-xsmall`, 70,830,722 parameters, last 2 of 12 encoder layers + pooler + classifier trainable (3,697,538 parameters), 1 epoch, batch 16, max length 128 tokens with head+tail truncation, learning rate 2e-5, 4 Torch threads, 767.6 s training time. Class weights were easy 1.8669 / hard 0.6829. Validation macro-F1 after the epoch was 0.5188 and AUROC 0.5466. The saved artifact was scored and benchmarked by `scripts/evaluate_router.py`: test accuracy 0.668, macro-F1 0.488, AUROC 0.497; ONNX INT8 export scored 0.676 accuracy / 0.477 macro-F1 / 0.500 AUROC. The original 2-epoch, 4-layer, max-length-256 configuration was too slow on this shared VM (about 8 s per step, projected over 1 hour); this reduced run is documented so the numbers are not mistaken for a full fine-tune.

---

## Evaluation harness

```bash
python evals/run_evals.py             # offline default: spawns a mock proxy, runs 161 prompts, prints + writes the table
```

This one command:

1. Starts the proxy on a free local port in mock mode with a temporary SQLite database, `ROUTER_BACKEND=baseline` (override with `--router-backend transformer` or `onnx`), memory cache, no admin key, and fallback disabled.
2. Sends three real HTTP passes over [`evals/prompts.jsonl`](evals/prompts.jsonl): always-frontier (explicit strong model), routed (`model=auto` + `x-router-cache: off`), and routed+cache (cache cleared first).
3. Judges every answer with the offline proxy scorer, or with an LLM judge when configured.
4. Computes latency p50/p95, routing p50/p95, cache hit rate, **hard-negative false-hit rate**, strong-call share, token-cost totals and cost saved.
5. Runs a **cost-quality Pareto curve** for thresholds 0.1 to 0.9 on a zero-delay spawned mock (unless `--pareto-curve off`; `--pareto-curve auto` skips it for external servers, `--pareto-curve on` forces it).
6. Writes [`evals/results.json`](evals/results.json) (summary, cache safety, Pareto curve and per-prompt rows) and [`evals/results.md`](evals/results.md), then prints the markdown table.

The prompt set has 161 requests: 120 base prompts + 21 near-duplicate rewrites + 10 true semantic paraphrases (`sp01a/b`–`sp10a/b`) + 10 hard-negative probes (`hn01a/b`–`hn10a/b`) across 40 cache groups. Hard negatives cover lowercase entity and object swaps, verb swaps, number swaps, negation, a proper noun at sentence start, a different system prompt, prior-turn context, a task-verb swap (compare/explain), and a short lowercase entity swap (spain/portugal).

To measure the optional ONNX cache embedder on the same prompts, using the recommended threshold from the sweep:

```bash
python evals/run_evals.py --cache-embedder onnx --cache-onnx-model-dir artifacts/cache_onnx \
  --cache-threshold 0.78 --out-prefix evals/results_onnx_cache
```

The output prefix keeps the optional run separate from the default results. The LLM judge is not involved in cache and router tables.

To rerun the threshold sweep (paraphrase hit rate vs hard-negative false-hit rate):

```bash
python evals/sweep_cache_threshold.py --cache-embedder onnx \
  --cache-onnx-model-dir artifacts/cache_onnx \
  --thresholds 0.60,0.65,0.70,0.75,0.78,0.80,0.82,0.85,0.86,0.90 \
  --out-prefix evals/cache_threshold_sweep
```

### Using an LLM judge

Set:

```bash
JUDGE_MODEL=gpt-4o-mini
JUDGE_BASE_URL=https://api.openai.com/v1
JUDGE_API_KEY=sk-...
python evals/run_evals.py
```

`JUDGE_BASE_URL`/`JUDGE_API_KEY` fall back to `OPENAI_BASE_URL`/`OPENAI_API_KEY`. A local OpenAI-compatible judge works with a non-OpenAI base URL and no key. The judge asks for `{"score": 0-100, "reason": "..."}` with temperature 0, parses JSON with a balanced-brace scanner that respects strings and escapes, caches repeated prompt/answer pairs in memory, and falls back to the offline scorer if a judge call fails. The failure count is recorded in `evaluation.judge.fallback_to_offline`; cache hit/entry counts from the judge are recorded too. If no usable judge is configured (or `--judge-mode offline` is passed), the offline scorer is used. Do not mix the two scales when comparing results.

### Evaluating real models

In another terminal, run the proxy with your real provider (see [Real providers, retries and tier fallback](#real-providers-retries-and-tier-fallback)), then:

```bash
python evals/run_evals.py --base-url http://127.0.0.1:8000
```

The harness reads model names and provider mode from `/health` and clears the server's cache before each pass. If the external server has `ADMIN_API_KEY` set, export the same `ADMIN_API_KEY` in the harness environment so its `x-admin-key` header is accepted. By default it sends two warm-up requests (one auto-routed, one explicit strong) that also consume provider tokens; add `--no-warmup` to skip them. Use `--limit N` for a smoke run. Example: `python evals/run_evals.py --limit 20 --out-prefix /tmp/smoke`.

### Offline proxy scorer (no key)

`evals/judge.py::score_offline` is deterministic and returns 0-100:

- 50% reference key-point coverage (fraction of content tokens from each key point found in the answer),
- 20% prompt-term relevance,
- 20% structure (sentence-like, organised with lines/bullets/code, developed length),
- 10% length calibration,
- up to 2 points from overlap with the full reference, capped at 100.

It rewards restating reference terms and looking structured. It cannot detect a fluent wrong answer. It exists so the harness and dashboard never need a paid key.

---

## Dashboard and deployable demo

- `/` is the short live demo: 8 preloaded sample prompts (click one to send), a custom prompt box, response details, live totals, and a cache-clear button. "Capital of France" followed by "Paraphrase (watch the cache)" shows a hit with zero model cost. "Germany (guard check)" misses because the proper-noun guard differs.
- `/dashboard` polls `/stats` every 3 seconds and shows requests, cache hit rate, estimated cost saved and spend, routing overhead p50/p95, end-to-end latency p50/p95, traffic by route, model/domain mix, cost comparison bars, live configuration and the latest 30 requests from SQLite. If `ADMIN_API_KEY` is set, the dashboard needs the key supplied (for example via a reverse proxy that adds the header); the static pages stay public.
- `/stats` percentiles and grouped breakdowns use only the newest 2,000 rows (`stats_window_rows`), while totals and costs cover the full log, so stats work stays bounded as the table grows.
- Both pages are plain HTML, CSS and JavaScript served by FastAPI. There is no Node build step and no external CDN dependency.

### Deploy a live demo

**Render (blueprint included):**

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint**, select the repository, and apply [`render.yaml`](render.yaml).
3. Render builds [`Dockerfile`](Dockerfile) and runs the service with `PROVIDER=mock`, `ROUTER_BACKEND=baseline`, and a `/health` check. No secrets are required for the offline demo. Add `ADMIN_API_KEY` in Render's Environment settings if the stats/admin endpoints should be protected.
4. Copy the service URL. `/` is the one-click demo and `/dashboard` is the dashboard.

**Docker anywhere:**

```bash
docker build -t adaptive-llm-router .
docker run --rm -p 8000:8000 adaptive-llm-router
```

The image installs only `requirements.txt` (FastAPI, uvicorn, httpx), copies the baseline artifact and config, and runs as a non-root user. It does **not** include Torch, the encoder, ONNX Runtime, the redis package, the dataset or the training scripts, which keeps it small enough for free tiers. To enable optional ONNX or Redis paths, extend the image with `requirements-onnx.txt` or `requirements-redis.txt` and mount/point to the local model files.

Notes: the free Render plan may spin down after idle time, and its local disk is ephemeral, so the SQLite log and in-memory cache reset on restart/redeploy. Use one worker with SQLite; use `CACHE_BACKEND=redis` plus a shared Redis instance if you need a shared cache across workers. This repository has not been live-deployed here — no Render account or Docker daemon was used.

---

## Tests

```bash
pytest -q
```

All tests pass offline with no API keys: **99 tests** on a tree with trained artifacts (98 passed and 1 skipped on a fresh clone where the saved-encoder artifact checks skip). They cover:

- **Cache (`tests/test_cache.py`, `tests/test_review_fixes.py`, `tests/test_phase2.py`):** exact and close-paraphrase hits, below-threshold misses, proper-noun/number/negation guard blocking, case-folded guard matching, task verbs kept in the guard, hyphenated/closed compounds, near-subset content blocking, all-message guards, lowercase entity/object swaps and system-prompt changes, unit-vector dot-product matching, guard-scoped bucket pruning, payload copying, clear and stats, semantic guard mode (lexical swap blocked, low-overlap paraphrase allowed), head+tail truncation, and mocked ONNX router/cache backends.
- **Router (`tests/test_router.py`):** domain tags, length rule, baseline artifact loading and scoring, threshold routing, auto fallback, bad-artifact validation, tokenizer wrapping with resolved `[CLS]`/`[SEP]` ids and identical PyTorch/ONNX input ids, and saved-artifact checks for the shipped baseline and fine-tuned encoder (skipped automatically when those artifacts are absent).
- **Proxy (`tests/test_proxy.py`):** health/models, simple→small and hard→strong routing, exact/paraphrase cache hits without a second provider call, entity-swap miss, generation-parameter scope, cache bypass header, explicit-model passthrough, cache clear, `/stats`, validation errors, provider failure → 502, static pages, and a real `AsyncOpenAI` client call over ASGI with `x-router-cache: HIT` on the second request.
- **Phase 3 (`tests/test_phase3.py`):** SSE streaming for auto miss/hit, passthrough and cache bypass, cache/log finalization after the stream, stream error events raising provider errors, `AsyncOpenAI` streaming, provider retries with jittered backoff on 429/5xx (and no retry on 400), upstream SSE parsing, explicit strong endpoint routing, tier fallback for complete and streaming (and non-retryable/no-fallback cases), Redis cache backend behavior with an in-memory fake client (hit/miss, namespace/guard, TTL expiry cleanup from the LRU set and scope set, dedup, batched `MGET` lookup, LRU eviction, clear/stats without `SCAN`), cache namespace changes with models, embedder, router backend and effective threshold, `ADMIN_API_KEY` protection, threshold-header gating, CORS headers on 413, and request-size rejection including `MAX_REQUEST_BYTES=0`.

The tests use a synthetic baseline artifact (logit = token count − 8) so routing decisions are deterministic and independent of the trained model. Provider retries, SSE parsing, tier fallback and Redis are tested with mocks/fakes; no live Redis server or paid provider was used.

---

## Where This Breaks and Trade-offs

- **The difficulty label is a weak proxy.** "GPT-4 or Claude-v1 won this Arena pair" is not the same as "this prompt is hard". Ties are counted as easy, which adds label noise; `tie (bothbad)` rows were dropped and conflicting labels on duplicate prompts were removed. The regularisation sweep on the baseline selected alpha 200 but the test AUROC stayed at 0.512 (CV 0.541 +/- 0.010), so the signal is weak. The test set has 745 examples from a 4,952-prompt pool, still small enough that a few points of accuracy are uncertain. The router is a demonstration of the method, not a validated predictor of model quality.
- **The fine-tuned encoders lost to a simple baseline.** On the held-out test split the baseline scored 0.705 accuracy / 0.499 macro-F1 / 0.5123 AUROC, the PyTorch encoder 0.668 / 0.488 / 0.4971 and ONNX INT8 0.676 / 0.477 / 0.5000. The encoder was only partially fine-tuned (last 2 layers, max length 128, 1 epoch, batch 16) on CPU because the full configuration was too slow on this shared VM; a full fine-tune, GPU, better labels or a distilled model might change this result.
- **The encoder overhead still misses its target.** The baseline meets 25 ms with a wide margin (1.19 ms p50 / 7.41 ms p95). PyTorch is 88.73 / 278.99 ms. ONNX INT8 improves PyTorch to 17.42 ms p50 (mean 24.74 ms) but misses the 25 ms p95 target at 92.14 ms and is about 15x slower than the baseline at p50. The live demo uses the baseline. Values vary between runs on the shared VM.
- **The router is conservative.** With the validation-tuned threshold of 0.49, 82.6% of eval prompts go to the strong model. That limits routing savings to 15.9% and keeps the routed median latency at strong-model levels. Raising the threshold sends more prompts to the cheap model and lowers cost, but it lowers hard-class recall and offline quality; the measured Pareto curve makes that trade-off explicit. The threshold is a business decision, not a fixed truth.
- **The cache is guarded lexical matching by default, not a general semantic cache.** It reliably catches close rewrites (21/21 near-duplicates in the eval), catches 0/10 open paraphrases with the default hash embedder, and had 0/10 false hits on the authored hard-negative probes after adding content-token guards over all messages. The optional ONNX MiniLM embedder at the recommended threshold of 0.78 caught 7/10 paraphrases with 0/10 false hits and 0/40 base hits, and raised routing/cache p50 from 1.54 ms to 9.25 ms. Both remain heuristic: the guard checks structural tokens and lexical overlap, not meaning, and a sufficiently novel wrong answer or a paraphrase below the vector threshold can still miss or mis-scope. The eval hard negatives are authored probes, not a guarantee against all real-world false hits. Tune the threshold and embedder for your traffic before trusting cache correctness.
- **Cache hit rate is a property of the workload.** The eval set deliberately contains 31 expected-hit repeat requests (19.3%) plus 10 hard negatives. The measured 13.0% hash hit rate (17.4% ONNX) is not a forecast. Real traffic with fewer repeats will save less; exact-duplicate traffic will save more.
- **Access control and limits are optional, not complete production hardening.** `ADMIN_API_KEY` can protect `/stats` and `/admin/*`, and `MAX_REQUEST_BYTES` rejects oversized bodies. There is still no rate limiting, user authentication, TLS termination, key rotation, audit log or per-tenant quota. `/`, `/dashboard`, `/health`, `/v1/*` and the demo remain open. Put the proxy behind a gateway before exposing real keys or real traffic.
- **Streaming and resilience are basic.** SSE streams are not resumed if a client disconnects mid-answer; requests that fail before the first byte can retry/fallback, but mid-stream failures emit an SSE error event and are not replayed. Tier fallback is off by default. Retry/fallback behavior was tested with mocked providers, not against a live rate-limited provider. Usage on streams without upstream usage chunks is estimated from text length.
- **Redis cache is optional and best-effort.** It enables a shared cache across workers, but reads/writes are non-transactional, the SQLite request log remains single-node, and no live Redis instance was available here to verify deployment behavior.
- **Quality is not measured on real models here.** Mock answers are deterministic templates; the offline scorer rewards structure and term overlap. The 56.5 vs 54.2 quality gap only tells you that the pipeline scored short template answers lower than structured ones. Run the harness with real endpoints and an LLM judge before making any quality claim. Latency in mock mode is simulated, and the p50 barely moves because most prompts route strong.
- **Cost figures are estimates with assumed prices.** Mock token counts are character-based approximations; prices come from `config/prices.json`. Provider invoices, cached-token discounts, reasoning tokens, retries and rate limits are not fully modelled. Failed attempts and retries are not separately billed in the estimate.
- **SQLite and single-process writes.** The request log is a local SQLite file. Use one worker for the log; multiple workers with Redis still write to separate local SQLite files unless each has its own path. Free hosting adds cold starts and lost data.
- **Limited OpenAI surface.** Text-only chat completions, with non-streaming and SSE streaming. Tool/function calling, `n > 1`, vision and audio are rejected or ignored. Explicit-model requests bypass routing and caching. The proxy is not a drop-in replacement for every OpenAI feature.
- **Dataset and environment drift.** The mirror URL and parquet file can change upstream; the SHA-256 above pins the file used here. Package versions are ranges in the requirements files; the exact observed versions used for the router numbers are in `evals/router_metrics.json` (`environment`). Different CPUs and Torch/ONNX builds will change encoder latency.

---

## Project structure

```text
.
├── router/
│   ├── app.py             FastAPI app, streaming, auth, body limit, static mounting
│   ├── service.py         cache → router → provider → retries/fallback → cost → log; SSE pipeline
│   ├── cache.py           in-memory semantic cache, guards, CacheBackend protocol
│   ├── redis_cache.py     optional Redis cache backend + backend factory
│   ├── embeddings.py      hash cache embedder + optional ONNX sentence embedder
│   ├── classifier.py      baseline, PyTorch/ONNX encoder backends, Router.decide
│   ├── domains.py         rule-based domain tags
│   ├── features.py        hashing embeddings, guards, difficulty features
│   ├── providers.py       MockProvider, OpenAICompatibleProvider, retries, SSE streaming
│   ├── storage.py         SQLite request log and dashboard summary
│   ├── stats.py           percentile helper
│   ├── config.py          environment settings
│   ├── static/            index.html, dashboard.html, style.css, demo.js, dashboard.js
│   └── __main__.py        `python -m router`
├── scripts/
│   ├── train_router.py    dataset → baselines → encoder → metrics
│   ├── evaluate_router.py saved-artifact test eval + latency (baseline, PyTorch, ONNX)
│   ├── export_router_onnx.py  FP32 ONNX export + dynamic INT8 quantization
│   └── router_common.py   data, metrics, report helpers
├── evals/
│   ├── prompts.jsonl      161 eval requests with references, key points and cache probe labels
│   ├── judge.py           LLM judge + offline proxy scorer
│   ├── run_evals.py       one-command HTTP harness, cache safety + Pareto sweep
│   ├── sweep_cache_threshold.py  ONNX/hash cache threshold sweep (paraphrase vs false hits)
│   ├── results.md/.json   measured strategy comparison (default hash cache)
│   ├── results_onnx_cache.md/.json  measured optional ONNX cache run
│   ├── cache_threshold_sweep.md/.json  measured cache threshold sweep
│   ├── router_results.md  measured router comparison
│   └── router_metrics.json  raw router metrics, sweeps and latency
├── models/router_baseline.json   committed baseline artifact
├── config/prices.json     assumed prices
├── tests/                 cache, router, proxy, review-fix, phase 2/3 tests
├── Dockerfile, render.yaml, .dockerignore, .env.example
├── requirements.txt, requirements-dev.txt, requirements-train.txt,
│   requirements-onnx.txt, requirements-redis.txt
└── README.md
```

Training outputs (`artifacts/`), the raw parquet, processed splits, the SQLite database and Python caches are gitignored. Re-run the training script to recreate the encoder artifact, then the export script for ONNX.
