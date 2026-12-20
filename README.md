# Adaptive LLM Router and Semantic Cache

**One-line pitch:** An OpenAI-compatible proxy that routes prompts by predicted difficulty, serves near-duplicate prompts from a guarded semantic cache, streams answers over SSE, and logs latency, tokens and estimated cost for every request.

The demo runs with **no API keys**: a deterministic mock provider makes the proxy, dashboard, tests and evals usable offline. Real OpenAI-compatible endpoints and local models are wired in through environment variables. Optional ONNX and Redis paths stay optional; the hashed embedder and in-memory cache remain the defaults.

**Try it locally in one command** (after the quick start below): open <http://localhost:8000> for the clickable demo, `/dashboard` for cost and routing metrics, and `/docs` for the OpenAPI page. A Render blueprint (`render.yaml`) and `Dockerfile` are included for a public live demo; see [Deploy a live demo](#deploy-a-live-demo).

---

## Measured results

All numbers on this page were measured on 2026-12-20 on a CPU-only shared Linux VM with **4 logical CPUs and 8 GB RAM**, Python 3.12.3. Latency varies between runs on a shared VM. Raw artifacts: [`evals/results.md`](evals/results.md), [`evals/results.json`](evals/results.json), [`evals/results_onnx_cache.md`](evals/results_onnx_cache.md), [`evals/results_onnx_cache.json`](evals/results_onnx_cache.json), [`evals/router_results.md`](evals/router_results.md), [`evals/router_metrics.json`](evals/router_metrics.json).

### Request strategies (offline mock, 156 prompts, default hash cache)

| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | False-hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 56.8 | 246.26 | 254.60 | n/a | n/a | n/a | 156/156 (100.0%) | $0.106415 | baseline |
| Routed | 52.0 | 244.82 | 251.92 | 0.781 / 1.901 | 0.0% (0/156) | n/a | 104/156 (66.7%) | $0.073148 | saves $0.033267 (31.3%) |
| Routed + cache | 51.9 | 246.10 | 261.98 | 2.133 / 4.476 | 12.2% (19/156) | 0.0% (0/8) | 90/156 (57.7%) | $0.063244 | saves $0.043171 (40.6%) |

**Read these conditions before quoting the table:**

- **Router:** the hashed-embedding baseline router, with its validation-tuned threshold of 0.49. This is the default router used by the live demo. The fine-tuned encoders scored lower on this test split and ran slower (see below).
- **Prompt set:** 156 requests = 118 base prompts + 20 near-duplicate rewrites + 10 true semantic paraphrases + 8 hard-negative probes, across 38 cache groups. **19.2% of requests (30/156) are expected-hit repeats**; the 8 hard negatives are expected misses. A real workload with fewer repeats gets fewer cache hits.
- **Latency is simulated.** The mock provider sleeps 60 ms for the small model and 240 ms for the strong model. Latency includes the full local HTTP round trip. Because 66.7% of prompts route to the strong model, the routed median is close to the strong-model latency. Real provider latency will differ.
- **Quality is an offline proxy score, not correctness.** It awards points for overlap with reference key points (50%), prompt-term relevance (20%), answer structure (20%) and length (10%), plus a small capped reference-overlap term. Answers come from deterministic mock templates. Use a real provider and an LLM judge (below) for real quality claims.
- **Cost is an estimate.** The mock provider estimates tokens as about four characters per token; prices are assumed values in [`config/prices.json`](config/prices.json): `mock-small` $0.15 input / $0.60 output per 1M tokens, `mock-strong` $2.50 / $10.00 per 1M tokens. These are not provider invoices.
- The `Routed` run used `x-router-cache: off`; the `Routed + cache` run started with an empty cache.

What the table says: routing cut estimated cost by 31.3% while sending 66.7% of prompts to the strong model. Adding the default hash cache reached 40.6% savings on this repeat-heavy mix. The offline proxy score dropped 4.8 points from always-frontier to routed. The cache caught 19 of 20 near-duplicates but none of the 10 open paraphrases; it raised no false hits on the 8 hard negatives.

### Cache safety and optional ONNX embedder (156 prompts)

`CACHE_EMBEDDER=onnx` uses a local quantized `Xenova/all-MiniLM-L6-v2` model (384 dimensions). Weights are not committed. This run used the same threshold (0.86) and prompt order:

| Probe type | Expected | Hash hits | ONNX hits |
|---|---|---:|---:|
| Near-duplicate rewrites | hit | 19/20 (95.0%) | 19/20 (95.0%) |
| True semantic paraphrases | hit | 0/10 (0.0%) | 2/10 (20.0%) |
| Hard negatives | miss | 0/8 false hits (0.0%) | 0/8 false hits (0.0%) |
| Base requests hitting an earlier entry | none | 0/38 | 0/38 |
| All expected-hit probes | hit | 19/30 (63.3%) | 21/30 (70.0%) |

Hard-negative kinds are one probe each: lowercase entity swap (france/germany), lowercase object swap (string/list), verb swap, number swap, negation, proper noun at sentence start, different system prompt, and prior-turn context.

| ONNX cache run | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 56.8 | 245.51 | 248.56 | n/a | n/a | 156/156 (100.0%) | $0.106415 | baseline |
| Routed | 52.0 | 246.02 | 248.71 | 1.024 / 1.758 | 0.0% (0/156) | 104/156 (66.7%) | $0.073148 | saves $0.033267 (31.3%) |
| Routed + cache | 51.7 | 252.02 | 267.50 | 8.575 / 16.675 | 13.5% (21/156) | 88/156 (56.4%) | $0.061964 | saves $0.044451 (41.8%) |

The optional embedder caught 2 of the 10 true paraphrases at the default threshold, stayed safe on all 8 hard negatives, and added about 8.6 ms p50 to routing/cache overhead on this CPU. The default remains `hash`.

### Cost-quality Pareto curve (router threshold 0.1 to 0.9)

Sweep run on a spawned mock server with simulated provider delay set to 0 ms; quality, tokens, cost and cache behavior are unchanged. All thresholds had a 0.0% false-hit rate (0/8) on the routed+cache pass. `Pareto` marks points not dominated by another measured threshold; duplicate rows (0.2, 0.9) are collapsed to the first threshold with the same cost and quality.

| Threshold | Routed quality | Routed strong calls | Routed cost (USD) | +cache quality | +cache strong calls | +cache cost (USD) | +cache hit rate | Pareto |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.1 | 56.8 | 156/156 | $0.106415 | 56.8 | 137/156 | $0.093230 | 12.2% | yes |
| 0.2 | 56.8 | 156/156 | $0.106415 | 56.8 | 137/156 | $0.093230 | 12.2% | no (duplicate) |
| 0.3 | 56.6 | 154/156 | $0.105318 | 56.6 | 135/156 | $0.092133 | 12.2% | yes |
| 0.4 | 55.2 | 138/156 | $0.095557 | 55.2 | 121/156 | $0.083596 | 12.2% | yes |
| 0.5 | 51.1 | 95/156 | $0.067014 | 51.1 | 84/156 | $0.059201 | 12.2% | yes |
| 0.6 | 46.6 | 42/156 | $0.031515 | 46.5 | 37/156 | $0.028208 | 12.2% | yes |
| 0.7 | 42.7 | 3/156 | $0.004487 | 42.7 | 3/156 | $0.004164 | 12.2% | yes |
| 0.8 | 42.4 | 0/156 | $0.002740 | 42.4 | 0/156 | $0.002417 | 12.2% | yes |
| 0.9 | 42.4 | 0/156 | $0.002740 | 42.4 | 0/156 | $0.002417 | 12.2% | no (duplicate) |

The curve shows the trade-off directly: raising the threshold sends fewer prompts to the strong model and lowers cost, but offline quality also falls. The default artifact threshold (0.49) sits near the 0.5 row.

### Router accuracy vs baselines (held-out test split, n = 803)

| Router | Accuracy | Macro-F1 | Balanced accuracy | AUROC | Routing p50 / p95 (ms) | 25 ms p50 target? |
|---|---:|---:|---:|---:|---:|---|
| Rule: prompt-length heuristic (threshold 8.0 tokens) | 0.603 | 0.534 | 0.534 | 0.5414 | not measured | n/a |
| Baseline: hashed n-gram embedding + logistic regression (threshold 0.49) | 0.570 | **0.536** | **0.541** | **0.5640** | **1.00 / 5.39** | **yes** |
| Fine-tuned encoder: `microsoft/deberta-v3-xsmall` (threshold 0.51) | 0.575 | 0.501 | 0.502 | 0.5328 | 100.37 / 297.49 | no |
| ONNX Runtime encoder, dynamic INT8 (threshold 0.51) | 0.573 | 0.492 | 0.494 | 0.5329 | 12.86 / 78.01 | p50 yes, p95 no |

- Labels are weak proxies from LMSYS Chatbot Arena outcomes, not human difficulty ratings. The baseline and encoders use the same 3,736 train / 799 validation / 803 test split (natural stratified 70/15/15, seed 42). Test hard:easy ratio is 2.042.
- Routing latency is the median/p95 of `Router.decide` including domain tagging, measured over 60 test prompts after warm-up with 4 Torch threads. The 70.8M-parameter encoder was fine-tuned on the last 4 of 12 encoder layers (7.25M trainable parameters), max length 256 with head+tail truncation, 2 epochs, 1,611.9 s on CPU. Full tables, epoch history and the ONNX export record are in [`evals/router_results.md`](evals/router_results.md) and [`evals/router_metrics.json`](evals/router_metrics.json).
- **The fine-tuned encoder did not beat the baseline on macro-F1, balanced accuracy or AUROC, and the PyTorch path missed the 25 ms p50 target.** The ONNX INT8 path reaches a 12.86 ms p50 (mean 24.45 ms) but misses the 25 ms p95 target (78.01 ms) and is about 13x slower than the baseline at p50 (about 14x at p95). The default stays `baseline`. ONNX weights are 87.4 MB INT8 vs 284.3 MB float32.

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
 |             guard: proper nouns + numbers + negations + content tokens|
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
2. **Scope:** the cache namespace is `requested_model|small=<SMALL_MODEL>|strong=<STRONG_MODEL>|embedder=<name>`, so a shared cache cannot serve answers cached under different active models or a different embedder. Within that namespace, lookups also require the same generation parameters (temperature, top-p, max tokens, stop, seed, response format, etc.) and compatible guard anchors. Explicit model requests bypass the cache.
3. **Guard:** `cache_guard_messages` extracts proper nouns, numbers, negations and content tokens from **all messages** (system and earlier turns included). Proper nouns are detected even at sentence start and lowercase forms are normalised. In strict mode (default hash embedder), all four sets must match. In semantic mode (ONNX embedder), anchors must match; when the lexical hash similarity is at least 0.70, content tokens must also match. That blocks lowercase entity/object swaps such as france/germany and string/list while allowing different wording when the neural vector is close.
4. **Match:** the best cosine similarity at or above `CACHE_THRESHOLD` (default 0.86) is a hit. Hits are free, update LRU order, and report `cache_hit`, `cache_similarity` and `cache_age_seconds` in the response / final SSE chunk. Entries are stored as unit vectors and matched with a dot product inside guard-scoped buckets.
5. **Store / evict:** a near-duplicate above the threshold replaces its old entry; expired entries are dropped lazily; when full, the least recently used entry is evicted (`CACHE_MAX_ENTRIES`, default 512). The default backend is Python memory; `CACHE_BACKEND=redis` stores the same structures under a key prefix in Redis for multiple workers.

### How the router decides

- **Baseline (default in the demo):** 2,048 hashed n-gram features plus six length/format features (log token count, capped token count, question marks, code fence, digit ratio, newlines), followed by a logistic regression trained in `scripts/train_router.py` with scikit-learn and exported to JSON. Runtime inference is plain Python (`weights · features + bias`) so the proxy needs no NumPy or scikit-learn.
- **Fine-tuned encoders:** `microsoft/deberta-v3-xsmall` sequence classifier. The runtime loads it from `artifacts/router_deberta/` and uses the saved float32 weights, the artifact's `max_length` (256) and head+tail truncation. The ONNX backend loads `model_int8.onnx` (or `model.onnx`) through ONNX Runtime. `ROUTER_BACKEND=auto` tries ONNX, then the PyTorch encoder, then the baseline; explicit `transformer` or `onnx` requires that artifact and its optional packages.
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
- Cache hits require the same namespace (requested alias, active model IDs, embedder), the same generation parameters and compatible guard tokens. Change `temperature`, the system message, or an entity/number, and the request misses.
- When `ADMIN_API_KEY` is set, `/stats` and `/admin/*` require `X-Admin-Key: <key>` or `Authorization: Bearer <key>` (constant-time compare); wrong or missing keys return HTTP 401. `/health`, `/v1/*` and the static pages stay open. When unset, the demo endpoints stay open.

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
| `ROUTER_MAX_LENGTH` | unset | Optional override; unset uses the trained max length stored in metrics (256). |
| `CACHE_ENABLED` | `true` | Set `false` to disable lookup and store. |
| `CACHE_THRESHOLD` | `0.86` | Cosine similarity threshold. |
| `CACHE_TTL_SECONDS` | `3600` | Entry lifetime. |
| `CACHE_MAX_ENTRIES` | `512` | LRU capacity. |
| `CACHE_EMBEDDING_DIM` | `512` | Hashed embedding width (hash embedder only). |
| `CACHE_EMBEDDER` | `hash` | `hash` (default, zero extra deps) or `onnx` (optional local sentence model). |
| `CACHE_ONNX_MODEL_DIR`, `CACHE_ONNX_MAX_LENGTH` | `artifacts/cache_onnx`, `256` | Optional ONNX cache embedder files (`tokenizer.json` and `model_quantized.onnx` or `model.onnx`). |
| `CACHE_BACKEND` | `memory` | `memory` (default) or `redis`. |
| `REDIS_URL`, `REDIS_KEY_PREFIX` | `redis://localhost:6379/0`, `llm_router:cache` | Redis connection and key prefix when `CACHE_BACKEND=redis`. |
| `ADMIN_API_KEY` | empty | Empty keeps `/stats` and `/admin/*` open. When set, require `X-Admin-Key` or `Authorization: Bearer`. |
| `MAX_REQUEST_BYTES` | `1048576` | Maximum request body size in bytes; larger bodies return HTTP 413. |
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

- For split endpoints, a routed call uses the small endpoint for `SMALL_MODEL` and the strong endpoint for `STRONG_MODEL`. Explicit-model passthrough calls use the default OpenAI base URL unless the model equals `SMALL_MODEL`. With a single gateway the endpoints are the same.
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

Measured result: 12.86 ms p50 / 78.01 ms p95 on 4 vCPUs, accuracy 0.573, macro-F1 0.492, AUROC 0.533. It does not beat the baseline on macro-F1/AUROC or latency and misses the p95 25 ms target, so baseline stays the default.

**Cache sentence embedder ONNX:**

Download `tokenizer.json` and `model_quantized.onnx` (or `model.onnx`) from `Xenova/all-MiniLM-L6-v2` on Hugging Face into `artifacts/cache_onnx/` (about 23 MB), then:

```bash
CACHE_EMBEDDER=onnx CACHE_ONNX_MODEL_DIR=artifacts/cache_onnx python -m router
```

Measured result at threshold 0.86: 2/10 true paraphrases hit, 0/8 hard-negative false hits, about +8.6 ms p50 routing/cache overhead. The files are not shipped; the default stays `hash`.

### Optional Redis cache backend

Install `requirements-redis.txt` (adds the `redis` package) and run Redis:

```bash
CACHE_BACKEND=redis REDIS_URL=redis://localhost:6379/0 REDIS_KEY_PREFIX=llm_router:cache python -m router
```

The Redis backend stores JSON entries with a Redis TTL under `prefix:entry:*`, scope lists under `prefix:scope:*`, a global LRU list under `prefix:lru`, and counters under `prefix:stats`. Calling `clear` deletes all `prefix:*` keys. All cache operations use the same guard/namespace rules as the memory backend. Cache reads/writes are several Redis calls, not a transaction, so concurrent writers can at worst cause an extra miss. This backend is unit-tested with an in-memory fake Redis client; **no live Redis server was available in this environment**, so it has not been exercised against a real Redis instance here.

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
- **Filters:** English, first turn (`turn == 1`), winner present (including `tie` and `tie (bothbad)`), exactly one side in the strong set `{gpt-4, claude-v1}`, prompt non-empty and at most 8,000 characters. This gives **5,993 eligible pairs**.
- **Label rule:** `hard = 1` only when the strong model won. `easy = 0` when the weak model won **or the outcome was a tie / tie (bothbad)**. Ties are treated as easy because neither model showed an advantage. Outcome counts: strong win 3,586; weak win 668; tie 652; tie (bothbad) 432.
- **Deduplication:** prompts are grouped by lowercased, whitespace-normalised text. Groups with conflicting labels are dropped (152); duplicate rows are collapsed (259 removed). Result: **5,338 unique labeled prompts** (easy 1,752 / hard 3,586).
- **Split and balance:** natural stratified 70/15/15 split (seed 42) with **no test-time undersampling**: train 3,736 (1,226 easy / 2,510 hard), validation 799 (262 / 537), test 803 (264 / 539). The test hard:easy ratio is 2.042. Class imbalance is handled with class weights in the encoder loss and `class_weight="balanced"` in baseline logistic regression. The processed split is written to `data/processed/router_dataset.jsonl` (gitignored) for `scripts/evaluate_router.py`.
- Check the upstream dataset's terms before redistributing raw rows. Domain tags do not come from the dataset; they are rules in `router/domains.py`.

### Training details and artifacts

`scripts/train_router.py` writes:

- `models/router_baseline.json` — committed baseline artifact (hash dim 2048, 6 length features, weights, bias, validation-tuned threshold 0.49, metrics, training metadata). Fit time 1.192 s; feature extraction 6.103 s. Runtime verification against scikit-learn differed by at most 5.1e-8 in probability.
- `artifacts/router_deberta/` — fine-tuned encoder saved in float32 plus tokenizer and `metrics.json` (gitignored, about 271 MB checkpoint). `scripts/export_router_onnx.py` adds `model.onnx` (284.3 MB), `model_int8.onnx` (87.4 MB) and `onnx_export.json`.
- `evals/router_metrics.json` and `evals/router_results.md` — dataset stats, metrics, epoch history, environment, ONNX and latency sections.

Shipped encoder run: `microsoft/deberta-v3-xsmall`, 70,830,722 parameters, last 4 of 12 encoder layers + pooler + classifier trainable (7,246,466 parameters), 2 epochs, batch 8, max length 256 tokens with head+tail truncation, learning rate 2e-5, 10% warmup, 4 Torch threads, 1,611.9 s training time. Class weights were easy 1.5237 / hard 0.7442. Epoch 1 validation macro-F1 was 0.5237; epoch 2 was 0.5386 and was selected; test accuracy 0.575, macro-F1 0.501. The saved artifact was scored and benchmarked by `scripts/evaluate_router.py`; ONNX INT8 export scored 0.573 accuracy / 0.492 macro-F1.

---

## Evaluation harness

```bash
python evals/run_evals.py             # offline default: spawns a mock proxy, runs 156 prompts, prints + writes the table
```

This one command:

1. Starts the proxy on a free local port in mock mode with a temporary SQLite database, `ROUTER_BACKEND=baseline` (override with `--router-backend transformer` or `onnx`), memory cache, no admin key, and fallback disabled.
2. Sends three real HTTP passes over [`evals/prompts.jsonl`](evals/prompts.jsonl): always-frontier (explicit strong model), routed (`model=auto` + `x-router-cache: off`), and routed+cache (cache cleared first).
3. Judges every answer with the offline proxy scorer, or with an LLM judge when configured.
4. Computes latency p50/p95, routing p50/p95, cache hit rate, **hard-negative false-hit rate**, strong-call share, token-cost totals and cost saved.
5. Runs a **cost-quality Pareto curve** for thresholds 0.1 to 0.9 on a zero-delay spawned mock (unless `--pareto-curve off`; `--pareto-curve auto` skips it for external servers, `--pareto-curve on` forces it).
6. Writes [`evals/results.json`](evals/results.json) (summary, cache safety, Pareto curve and per-prompt rows) and [`evals/results.md`](evals/results.md), then prints the markdown table.

The prompt set has 156 requests: 118 base prompts + 20 near-duplicate rewrites + 10 true semantic paraphrases (`sp01a/b`–`sp10a/b`) + 8 hard-negative probes (`hn01a/b`–`hn08a/b`) across 38 cache groups. Hard negatives cover lowercase entity and object swaps, verb swaps, number swaps, negation, a proper noun at sentence start, a different system prompt and prior-turn context.

To measure the optional ONNX cache embedder on the same prompts:

```bash
python evals/run_evals.py --cache-embedder onnx --cache-onnx-model-dir artifacts/cache_onnx \
  --out-prefix evals/results_onnx_cache
```

The output prefix keeps the optional run separate from the default results. The LLM judge is not involved in cache and router tables.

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

All tests pass offline with no API keys: **85 tests** on a tree with trained artifacts (84 passed and 1 skipped on a fresh clone where the saved-encoder artifact checks skip). They cover:

- **Cache (`tests/test_cache.py`, `tests/test_review_fixes.py`, `tests/test_phase2.py`):** exact and close-paraphrase hits, below-threshold misses, proper-noun/number/negation guard blocking, all-message guards, lowercase entity/object swaps and system-prompt changes, unit-vector dot-product matching, guard-scoped bucket pruning, payload copying, clear and stats, semantic guard mode (lexical swap blocked, low-overlap paraphrase allowed), head+tail truncation, and mocked ONNX router/cache backends.
- **Router (`tests/test_router.py`):** domain tags, length rule, baseline artifact loading and scoring, threshold routing, auto fallback, bad-artifact validation, and saved-artifact checks for the shipped baseline and fine-tuned encoder (skipped automatically when those artifacts are absent).
- **Proxy (`tests/test_proxy.py`):** health/models, simple→small and hard→strong routing, exact/paraphrase cache hits without a second provider call, entity-swap miss, generation-parameter scope, cache bypass header, explicit-model passthrough, cache clear, `/stats`, validation errors, provider failure → 502, static pages, and a real `AsyncOpenAI` client call over ASGI with `x-router-cache: HIT` on the second request.
- **Phase 3 (`tests/test_phase3.py`):** SSE streaming for auto miss/hit, passthrough and cache bypass, cache/log finalization after the stream, `AsyncOpenAI` streaming, provider retries with jittered backoff on 429/5xx (and no retry on 400), upstream SSE parsing, tier fallback for complete and streaming (and non-retryable/no-fallback cases), Redis cache backend behavior with an in-memory fake client (hit/miss, namespace/guard, TTL expiry, LRU eviction, clear/stats), cache namespace changes with models and embedder, `ADMIN_API_KEY` protection, and 413 request-size rejection.

The tests use a synthetic baseline artifact (logit = token count − 8) so routing decisions are deterministic and independent of the trained model. Provider retries, SSE parsing, tier fallback and Redis are tested with mocks/fakes; no live Redis server or paid provider was used.

---

## Where This Breaks and Trade-offs

- **The difficulty label is a weak proxy.** "GPT-4 or Claude-v1 won this Arena pair" is not the same as "this prompt is hard". Ties are counted as easy, which adds label noise; conflicting labels on duplicate prompts were dropped. The test set has 803 examples from a 5,338-prompt pool, still small enough that a few points of accuracy are uncertain. The router is a demonstration of the method, not a validated predictor of model quality.
- **The fine-tuned encoders lost to a simple baseline.** On the held-out test split the baseline scored 0.570 accuracy / 0.536 macro-F1 / 0.564 AUROC, the PyTorch encoder 0.575 / 0.501 / 0.533 and ONNX INT8 0.573 / 0.492 / 0.533. The length heuristic has the highest raw accuracy (0.603) but a similar macro-F1 (0.534) and lower AUROC (0.5414). The encoder was only partially fine-tuned (last 4 layers, max length 256, 2 epochs) on CPU; a full fine-tune, GPU, better labels or a distilled model might change this result.
- **The encoder overhead still misses its target.** The baseline meets 25 ms with a wide margin (1.00 ms p50 / 5.39 ms p95). PyTorch is 100.37 / 297.49 ms. ONNX INT8 improves PyTorch to 12.86 ms p50 (mean 24.45 ms) but misses the 25 ms p95 target at 78.01 ms and is about 13x slower than the baseline at p50. The live demo uses the baseline. Values vary between runs on the shared VM.
- **The router is conservative.** With the validation-tuned threshold of 0.49, 66.7% of eval prompts go to the strong model. That limits routing savings to 31.3% and keeps the routed median latency at strong-model levels. Raising the threshold sends more prompts to the cheap model and lowers cost, but it lowers hard-class recall and offline quality; the measured Pareto curve makes that trade-off explicit. The threshold is a business decision, not a fixed truth.
- **The cache is guarded lexical matching by default, not a general semantic cache.** It reliably catches close rewrites (19/20 near-duplicates in the eval), catches 0/10 open paraphrases with the default hash embedder, and had 0/8 false hits on the authored hard-negative probes after adding content-token guards over all messages. The optional ONNX MiniLM embedder caught 2/10 paraphrases at threshold 0.86 with 0/8 false hits and ~8.6 ms extra routing overhead. Both remain heuristic: the guard checks structural tokens and lexical overlap, not meaning, and a sufficiently novel wrong answer or a paraphrase below the vector threshold can still miss or mis-scope. The eval hard negatives are authored probes, not a guarantee against all real-world false hits. Tune the threshold and embedder for your traffic before trusting cache correctness.
- **Cache hit rate is a property of the workload.** The eval set deliberately contains 30 expected-hit repeat requests (19.2%) plus 8 hard negatives. The measured 12.2% hash hit rate (13.5% ONNX) is not a forecast. Real traffic with fewer repeats will save less; exact-duplicate traffic will save more.
- **Access control and limits are optional, not complete production hardening.** `ADMIN_API_KEY` can protect `/stats` and `/admin/*`, and `MAX_REQUEST_BYTES` rejects oversized bodies. There is still no rate limiting, user authentication, TLS termination, key rotation, audit log or per-tenant quota. `/`, `/dashboard`, `/health`, `/v1/*` and the demo remain open. Put the proxy behind a gateway before exposing real keys or real traffic.
- **Streaming and resilience are basic.** SSE streams are not resumed if a client disconnects mid-answer; requests that fail before the first byte can retry/fallback, but mid-stream failures emit an SSE error event and are not replayed. Tier fallback is off by default. Retry/fallback behavior was tested with mocked providers, not against a live rate-limited provider. Usage on streams without upstream usage chunks is estimated from text length.
- **Redis cache is optional and best-effort.** It enables a shared cache across workers, but reads/writes are non-transactional, the SQLite request log remains single-node, and no live Redis instance was available here to verify deployment behavior.
- **Quality is not measured on real models here.** Mock answers are deterministic templates; the offline scorer rewards structure and term overlap. The 56.8 vs 52.0 quality gap only tells you that the pipeline scored short template answers lower than structured ones. Run the harness with real endpoints and an LLM judge before making any quality claim. Latency in mock mode is simulated, and the p50 barely moves because most prompts route strong.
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
│   ├── prompts.jsonl      156 eval requests with references, key points and cache probe labels
│   ├── judge.py           LLM judge + offline proxy scorer
│   ├── run_evals.py       one-command HTTP harness, cache safety + Pareto sweep
│   ├── results.md/.json   measured strategy comparison (default hash cache)
│   ├── results_onnx_cache.md/.json  measured optional ONNX cache run
│   └── router_results.md/.json      measured router comparison
├── models/router_baseline.json   committed baseline artifact
├── config/prices.json     assumed prices
├── tests/                 cache, router, proxy, review-fix, phase 2/3 tests
├── Dockerfile, render.yaml, .dockerignore, .env.example
├── requirements.txt, requirements-dev.txt, requirements-train.txt,
│   requirements-onnx.txt, requirements-redis.txt
└── README.md
```

Training outputs (`artifacts/`), the raw parquet, processed splits, the SQLite database and Python caches are gitignored. Re-run the training script to recreate the encoder artifact, then the export script for ONNX.
