# Adaptive LLM Router and Semantic Cache

**One-line pitch:** An OpenAI-compatible proxy that routes prompts by predicted difficulty, serves near-duplicate prompts from a semantic cache, and logs latency, tokens and estimated cost for every request.

The demo runs with **no API keys**: a deterministic mock provider makes the proxy, dashboard, tests and evals usable offline. Real OpenAI-compatible endpoints and local models are wired in through environment variables.

**Try it locally in one command** (after the quick start below): open <http://localhost:8000> for the clickable demo, `/dashboard` for cost and routing metrics, and `/docs` for the OpenAPI page. A Render blueprint (`render.yaml`) and `Dockerfile` are included for a public live demo; see [Deploy a live demo](#deploy-a-live-demo).

---

## Measured results

All numbers on this page were measured on 2026-12-19 on a Linux VM with **2 logical CPUs and 4 GB RAM**, Python 3.12.3. Raw artifacts: [`evals/results.md`](evals/results.md), [`evals/results.json`](evals/results.json), [`evals/router_results.md`](evals/router_results.md), [`evals/router_metrics.json`](evals/router_metrics.json).

### Request strategies (offline mock, 120 prompts)

| Strategy | Quality (/100) | Latency p50 (ms) | Latency p95 (ms) | Routing p50 / p95 (ms) | Cache hit rate | Strong-model calls | Est. cost (USD) | Cost vs always-frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always frontier | 54.5 | 246.91 | 250.46 | n/a | n/a | 120/120 (100.0%) | $0.082240 | baseline |
| Routed | 51.3 | 247.49 | 249.83 | 0.722 / 1.328 | 0.0% (0/120) | 92/120 (76.7%) | $0.064868 | saves $0.017372 (21.1%) |
| Routed + cache | 51.3 | 248.14 | 255.88 | 1.272 / 4.682 | 16.7% (20/120) | 92/120 (76.7%) | $0.053346 | saves $0.028894 (35.1%) |

**Read these conditions before quoting the table:**

- **Router:** the hashed-embedding baseline router, with its validation-tuned threshold of 0.47. This is the router used by the live demo. The fine-tuned encoder scored lower (see below).
- **Prompt set:** 120 requests = 100 base prompts + 20 near-duplicate rewrites in 20 cache groups. **16.7% of requests are deliberate repeats.** A real workload with fewer repeats gets fewer cache hits.
- **Latency is simulated.** The mock provider sleeps 60 ms for the small model and 240 ms for the strong model. Latency includes the full local HTTP round trip. Because 76.7% of prompts route to the strong model, the routed median is still close to the strong-model latency. Real provider latency will differ.
- **Quality is an offline proxy score, not correctness.** It awards points for overlap with reference key points (50%), prompt-term relevance (20%), answer structure (20%) and length (10%), plus a small capped reference-overlap term. Answers come from deterministic mock templates. Use a real provider and an LLM judge (below) for real quality claims.
- **Cost is an estimate.** The mock provider estimates tokens as about four characters per token; prices are assumed values in [`config/prices.json`](config/prices.json): `mock-small` $0.15 input / $0.60 output per 1M tokens, `mock-strong` $2.50 / $10.00 per 1M tokens. These are not provider invoices.
- The `Routed` run used `x-router-cache: off`; the `Routed + cache` run started with an empty cache.

What the table says: routing cut estimated cost by 21.1% while sending 76.7% of prompts to the strong model. Adding the cache reached 35.1% savings on this repeat-heavy mix. The offline proxy score dropped 3.2 points from always-frontier to routed.

### Router accuracy vs baselines (held-out test split, n = 305)

| Router | Accuracy | Macro-F1 | Balanced accuracy | AUROC | Routing p50 / p95 (ms) | 25 ms target? |
|---|---:|---:|---:|---:|---:|---|
| Rule: prompt-length heuristic (threshold 12 tokens) | 0.485 | 0.471 | 0.484 | 0.4813 | not measured | n/a |
| Baseline: hashed n-gram embedding + logistic regression (threshold 0.47) | **0.603** | **0.531** | **0.531** | **0.5315** | **0.73 / 2.93** | **yes** |
| Fine-tuned encoder: `microsoft/deberta-v3-xsmall` (threshold 0.67) | 0.534 | 0.495 | 0.497 | 0.5028 | 369.96 / 736.48 | no |

- Labels are weak proxies from LMSYS Chatbot Arena outcomes, not human difficulty ratings. The baseline and the encoder are trained on the same 1,414-example training split, tuned on 303 validation examples, and scored once on 305 test examples.
- Routing latency is the median/p95 of `Router.decide` including domain tagging, measured over 60 test prompts after warm-up on 1 Torch thread. The 70.8M-parameter encoder was fine-tuned on the last 4 of 12 encoder layers (7.25M trainable parameters), max length 96, 2 epochs, 680 s on CPU. Full tables and epoch history: [`evals/router_results.md`](evals/router_results.md).
- **The fine-tuned encoder did not beat the baseline and missed the 25 ms overhead target by a wide margin.** The live demo therefore uses the baseline router. The encoder is still implemented, trained, saved and tested; set `ROUTER_BACKEND=transformer` after training to use it.

---

## Architecture

```text
 Client / OpenAI SDK
        |
        |  POST /v1/chat/completions   { "model": "auto", "messages": [...] }
        v
 +-----------------------------------------------------------------------+
 | FastAPI proxy (router/app.py -> router/service.py)                    |
 |                                                                       |
 |   model != "auto" ?                                                   |
 |        yes -> Provider passthrough (no routing, no cache)             |
 |        no  ->                                                         |
 |          1. Semantic cache lookup                                     |
 |             hash_embed(all messages) -> cosine scan                    |
 |             guard: proper nouns + numbers + negations must match      |
 |             hit  -> return stored answer, cost $0, log                |
 |             miss ->                                                   |
 |          2. Complexity router                                         |
 |             baseline: hashed features -> logistic regression          |
 |             or encoder: fine-tuned DeBERTa-v3-xsmall                  |
 |             + rule-based domain tag; hard p >= threshold -> strong    |
 |          3. Provider call                                             |
 |             MockProvider (deterministic, offline, simulated delay)    |
 |             or OpenAICompatibleProvider (small / strong endpoints)    |
 |          4. Store answer in cache (TTL + LRU + max entries)           |
 |          5. Cost estimate, response with `router` block, SQLite log   |
 +-----------------------------------------------------------------------+
        |                                      |
        |  OpenAI-shaped completion + extra    |  GET /stats
        |  `router` field + x-router-* headers v
        |                              SQLite request log
        |                                      |
        v                                      v
   Client / OpenAI SDK                 /dashboard  (cards, charts, recent requests)
                                       /            (one-click sample prompts)
```

### How the cache decides a hit

1. **Embed:** signed feature hashing over word unigrams, word bigrams and character 4-grams (512 dimensions by default) into a unit vector. Text is lowercased, contractions are expanded and simple plurals are normalised first. This is a *lexical* embedding, not a neural sentence embedding.
2. **Scope:** the lookup only considers entries with the same requested-model namespace (`auto`), the same generation parameters (temperature, top-p, max tokens, stop, seed, response format, etc.) and the same guard anchors. Explicit model requests bypass the cache.
3. **Guard:** `cache_guard` extracts proper nouns, numbers and negation words from the user prompt. All three sets must match exactly. This blocks false hits such as "capital of France" vs "capital of Germany" or "World War I" vs "World War II" even when the vectors are close.
4. **Match:** the best cosine similarity at or above `CACHE_THRESHOLD` (default 0.86) is a hit. Hits are free, update LRU order, and report `cache_hit`, `cache_similarity` and `cache_age_seconds` in the response.
5. **Store / evict:** a near-duplicate above the threshold replaces its old entry; expired entries are dropped lazily; when full, the least recently used entry is evicted (`CACHE_MAX_ENTRIES`, default 512).

### How the router decides

- **Baseline (default in the demo):** 2,048 hashed n-gram features plus six length/format features (log token count, capped token count, question marks, code fence, digit ratio, newlines), followed by a logistic regression trained in `scripts/train_router.py` with scikit-learn and exported to JSON. Runtime inference is plain Python (`weights · features + bias`) so the proxy needs no NumPy or scikit-learn.
- **Fine-tuned encoder:** `microsoft/deberta-v3-xsmall` sequence classifier. The runtime loads it from `artifacts/router_deberta/` and uses the saved float16 weights. Training converts the checkpoint to float32 first, because AdamW underflows in float16 after the first step.
- **Domain tags:** rule-based keyword scores into `coding`, `math`, `writing`, `reasoning`, `factual` or `general`. LMSYS has no domain labels, so domains are not learned and do not affect routing.
- **Threshold:** if `ROUTER_THRESHOLD` is unset, the router uses the threshold stored in the loaded artifact (tuned on validation by macro-F1). Setting the environment variable overrides it.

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

`ROUTER_BACKEND=baseline` keeps startup fast even if you trained the encoder. On a fresh clone, `auto` also falls back to the baseline because the encoder artifact is not committed.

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
print(getattr(first, "router", None))   # cache_hit, routed_model, difficulty, domain, routing_ms, costs

second = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "What's the capital city of France?"}],
)
print(second.router["cache_hit"], second.router["cache_similarity"])   # True 0.868 on the default cache

raw = client.chat.completions.with_raw_response.create(
    model="auto",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(raw.headers["x-router-cache"], raw.headers["x-router-model"], raw.headers["x-router-latency-ms"])
```

Or with `curl`:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Send the same (or a close paraphrase) again and the `router.cache_hit` field becomes `true`, `estimated_cost_usd` becomes `0.0`, and `cost_saved_usd` is reported.

### API surface

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completion. `model: "auto"` routes and caches; any explicit model passes through. |
| `GET /v1/models` | Lists the auto alias plus the configured small and strong models. |
| `GET /health` | Provider mode, router backend, cache flag, model names. |
| `GET /stats` | Dashboard summary from SQLite plus live cache and router state. |
| `POST /admin/cache/clear` | Clears the in-memory cache. No auth; demo use only. |
| `GET /` and `GET /dashboard` | Static demo and dashboard pages. |

Response headers on completions: `x-router-cache` (`HIT`, `MISS`, `BYPASS`), `x-router-route` (`cache`, `small`, `strong`, `passthrough`), `x-router-model`, `x-router-routing-ms`, `x-router-latency-ms`.

The response body is a normal chat completion plus a top-level `router` object:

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
    "threshold": 0.47,
    "hard_probability": 0.436,
    "difficulty": "simple",
    "domain": "factual",
    "domain_confidence": 1.0,
    "routing_ms": 1.28,
    "estimated_cost_usd": 0.00000675,
    "always_frontier_cost_usd": 0.0001125,
    "cost_saved_usd": 0.00010575,
    "provider": "mock"
  }
}
```

Usage and cost fields on a cache hit reflect the cached answer's original token counts; the actual request cost is `0.0`.

### Request rules and limits

- `model` is required. Use the `AUTO_MODEL` value (default `auto`) to route and cache. Any other model name is a passthrough call: no routing, no cache lookup, no cache store (`x-router-cache: BYPASS`).
- `x-router-cache: off` on an `auto` request skips cache lookup and store but still routes. This is what the eval harness uses for the `Routed` strategy.
- Text chat only. `stream: true`, `tools`/`functions` and `n != 1` return HTTP 400 with an OpenAI-style `error` object. Message `content` may be a string or a list of text parts.
- Cache hits require the same generation parameters and guard anchors. Change `temperature`, the system message, or an entity/number, and the request misses.

---

## Configuration

Copy `.env.example` if useful; the app reads environment variables directly. Defaults are for the free offline demo.

| Variable | Default | Notes |
|---|---|---|
| `PROVIDER` | `mock` | `mock` or `openai` (any OpenAI-compatible endpoint). |
| `AUTO_MODEL` / `SMALL_MODEL` / `STRONG_MODEL` | `auto` / `mock-small` / `mock-strong` | Set real model IDs when using a real provider. |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | OpenAI URL, empty | Default endpoint/key for both tiers. |
| `SMALL_BASE_URL`, `SMALL_API_KEY`, `STRONG_BASE_URL`, `STRONG_API_KEY` | empty | Optional per-tier overrides. A local small model can use its own base URL. |
| `ROUTER_BACKEND` | `auto` | `auto` = encoder if `artifacts/router_deberta/` exists, else baseline; `baseline`; `transformer`. |
| `ROUTER_MODEL_DIR` | `artifacts/router_deberta` | Fine-tuned encoder directory. |
| `ROUTER_BASELINE_PATH` | `models/router_baseline.json` | Baseline classifier artifact. |
| `ROUTER_THRESHOLD` | unset | Optional override; unset uses the artifact's validation-tuned threshold. |
| `CACHE_ENABLED` | `true` | Set `false` to disable lookup and store. |
| `CACHE_THRESHOLD` | `0.86` | Cosine similarity threshold. |
| `CACHE_TTL_SECONDS` | `3600` | Entry lifetime. |
| `CACHE_MAX_ENTRIES` | `512` | LRU capacity. |
| `CACHE_EMBEDDING_DIM` | `512` | Hashed embedding width. |
| `PRICING_PATH` | `config/prices.json` | USD per 1M input/output tokens, keyed by model name. Unknown models cost 0. |
| `MOCK_SMALL_LATENCY_MS`, `MOCK_STRONG_LATENCY_MS` | `60`, `240` | Simulated provider delay in mock mode. |
| `DB_PATH` | `data/router.db` | SQLite request log. |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Server bind settings. |
| `CORS_ORIGINS` | `*` | Comma-separated origins, or `*`. |

### Real providers and local small models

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

- For split endpoints, a routed call uses the small endpoint for `SMALL_MODEL` and the strong endpoint for `STRONG_MODEL`. Explicit-model passthrough calls use the strong endpoint only when the model equals `STRONG_MODEL`; otherwise the small endpoint. With a single gateway the two endpoints are the same.
- Upstream errors are returned as HTTP 502 with an OpenAI-style error body.
- **Update `config/prices.json` with the real model IDs and prices.** If a model name is missing, its estimated cost is 0. Real provider usage is used for tokens when present.
- Do not commit keys. On Render, add them in the service's Environment settings.

---

## Router training and dataset

Everything is reproduced by:

```bash
# CPU-only machine: install torch from the CPU index first (avoids a large CUDA wheel)
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
pip install -r requirements-train.txt

python scripts/train_router.py                         # downloads data if needed, trains both baselines + encoder
python scripts/evaluate_router.py --latency-samples 60 # re-evaluates saved artifacts + routing latency
```

### Dataset loading and weak labels

- **Source:** `agie-ai/lmsys-chatbot_arena_conversations`, a public, non-gated mirror of `lmsys/chatbot_arena_conversations` on Hugging Face (33,000 rows). The script downloads the parquet file to `data/arena.parquet` if it is missing. The row data is gitignored; the eval scripts never download it again.
  - URL: `https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations/resolve/main/data/train-00000-of-00001-f4a410a7274a9509.parquet`
  - SHA-256 of the file used for the reported run: `c105c2abd35ca21257620b8fa7215e43d47cebd0bdfcd9c900b15508989fb76e`
- **Filters:** English, first turn (`turn == 1`), decisive winner (`model_a` or `model_b`), exactly one side in the strong set `{gpt-4, claude-v1}`, prompt non-empty and at most 8,000 characters. This gives **4,716 eligible pairs**.
- **Label rule:** `hard = 1` when the strong model won the pair; `easy = 0` when the weaker model won. This measures "where a frontier-class model added value over a weaker model" as a proxy for prompt difficulty. It is noisy and not a human difficulty label.
- **Deduplication:** prompts are grouped by lowercased, whitespace-normalised text. Groups with conflicting labels are dropped (55); duplicates within a group are collapsed. Result: **4,357 unique labeled prompts**.
- **Balancing and split:** the hard class is randomly undersampled to 2:1 versus easy (seed 42), then stratified 70/15/15 into **train 1,414 / validation 303 / test 305** (easy/hard: 471/943, 101/202, 102/203). The test split is never used for fitting or threshold selection. The processed split is written to `data/processed/router_dataset.jsonl` (gitignored) for `scripts/evaluate_router.py`.
- Check the upstream dataset's terms before redistributing raw rows. Domain tags do not come from the dataset; they are rules in `router/domains.py`.

### Training details and artifacts

`scripts/train_router.py` writes:

- `models/router_baseline.json` — committed baseline artifact (hash dim 2048, 6 length features, weights, bias, validation-tuned threshold 0.47, metrics, training metadata). Runtime verification against scikit-learn differed by at most 5.2e-8 in probability.
- `artifacts/router_deberta/` — fine-tuned encoder in float16 plus tokenizer and `metrics.json` (gitignored, about 136 MB).
- `evals/router_metrics.json` and `evals/router_results.md` — dataset stats, metrics, epoch history, environment.

Shipped encoder run: `microsoft/deberta-v3-xsmall`, 70,830,722 parameters, last 4 of 12 encoder layers + pooler + classifier trainable (7,246,466 parameters), 2 epochs, batch 8, max length 96 tokens, learning rate 2e-5, 10% warmup, 1 Torch thread, 680.2 s training time. Epoch 1 had the best validation macro-F1 (0.561 vs 0.558) and was selected; its test accuracy was 0.534.

A full fine-tune (`--trainable-layers 0 --batch-size 16 --max-length 128`) was killed by the 4 GB memory limit on this VM, so the shipped encoder run uses partial fine-tuning. It is a compute-budget result, not evidence that DeBERTa cannot learn this task.

`scripts/evaluate_router.py` reloads the saved artifacts, recomputes test metrics, and benchmarks `Router.decide` on 60 test prompts after warm-up. Note that the saved encoder is float16 while training ran in float32; the re-evaluated test accuracy from the saved artifact is 0.5344 (reported table 0.534).

---

## Evaluation harness

```bash
python evals/run_evals.py             # offline default: spawns a mock proxy, runs 120 prompts, prints + writes the table
```

This one command:

1. Starts the proxy on a free local port in mock mode with a temporary SQLite database and `ROUTER_BACKEND=baseline` (override with `--router-backend transformer`).
2. Sends three real HTTP passes over [`evals/prompts.jsonl`](evals/prompts.jsonl): always-frontier (explicit strong model), routed (`model=auto` + `x-router-cache: off`), and routed+cache (cache cleared first).
3. Judges every answer with the offline proxy scorer, or with an LLM judge when configured.
4. Computes latency p50/p95, routing p50/p95, cache hit rate, strong-call share, token-cost totals and cost saved.
5. Writes [`evals/results.json`](evals/results.json) (summary plus per-prompt rows) and [`evals/results.md`](evals/results.md), then prints the markdown table.

The prompt set has 120 requests: 100 base prompts plus 20 near-duplicate rewrites in 20 groups (factual 24, math 24, coding 25, writing 18, reasoning 29), each with a reference answer and key points. The 20 rewrite requests are the only expected cache hits. Check the set for accidental collisions with:

```bash
python - <<'PY'
import json
from router.cache import SemanticCache
from router.features import cache_guard, hash_embed
rows = [json.loads(line) for line in open("evals/prompts.jsonl") if line.strip()]
cache = SemanticCache(threshold=0.86, ttl_seconds=3600, max_entries=512, dim=512)
hits = 0
for row in rows:
    text = "user: " + row["prompt"]
    hit = cache.lookup("auto", "{}", hash_embed(text, 512), cache_guard(row["prompt"]))
    if hit:
        hits += 1
    else:
        cache.put("auto", "{}", hash_embed(text, 512), {"id": row["id"]}, guard=cache_guard(row["prompt"]))
print(len(rows), "prompts,", hits, "cache hits")
PY
```

### Using an LLM judge

Set:

```bash
JUDGE_MODEL=gpt-4o-mini
JUDGE_BASE_URL=https://api.openai.com/v1
JUDGE_API_KEY=sk-...
python evals/run_evals.py
```

`JUDGE_BASE_URL`/`JUDGE_API_KEY` fall back to `OPENAI_BASE_URL`/`OPENAI_API_KEY`. A local OpenAI-compatible judge works with a non-OpenAI base URL and no key. The judge asks for `{"score": 0-100, "reason": "..."}` with temperature 0, caches repeated prompt/answer pairs in memory, and falls back to the offline scorer if a judge call fails. The failure count is recorded in `evaluation.judge.fallback_to_offline`. If no usable judge is configured (or `--judge-mode offline` is passed), the offline scorer is used. Do not mix the two scales when comparing results.

### Evaluating real models

In another terminal, run the proxy with your real provider (see [Real providers and local small models](#real-providers-and-local-small-models)), then:

```bash
python evals/run_evals.py --base-url http://127.0.0.1:8000
```

The harness reads model names and provider mode from `/health` and clears the server's cache before each pass. By default it sends two warm-up requests (one auto-routed, one explicit strong) that also consume provider tokens; add `--no-warmup` to skip them. Use `--limit N` for a smoke run. Example: `python evals/run_evals.py --limit 20 --out-prefix /tmp/smoke`.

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

- `/` is the short live demo: 8 preloaded sample prompts (click one to send), a custom prompt box, response details, live totals, and a cache-clear button. "Capital of France" followed by "Paraphrase (watch the cache)" shows a 0.868-similarity hit with zero model cost. "Germany (guard check)" misses because the proper-noun guard differs.
- `/dashboard` polls `/stats` every 3 seconds and shows requests, cache hit rate, estimated cost saved and spend, routing overhead p50/p95, end-to-end latency p50/p95, traffic by route, model/domain mix, cost comparison bars, live configuration and the latest 30 requests from SQLite.
- Both pages are plain HTML, CSS and JavaScript served by FastAPI. There is no Node build step and no external CDN dependency.

### Deploy a live demo

**Render (blueprint included):**

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint**, select the repository, and apply [`render.yaml`](render.yaml).
3. Render builds [`Dockerfile`](Dockerfile) and runs the service with `PROVIDER=mock`, `ROUTER_BACKEND=baseline`, and a `/health` check. No secrets are required for the offline demo.
4. Copy the service URL. `/` is the one-click demo and `/dashboard` is the dashboard. Put that URL on your resume.

**Docker anywhere:**

```bash
docker build -t adaptive-llm-router .
docker run --rm -p 8000:8000 adaptive-llm-router
```

The image installs only `requirements.txt` (FastAPI, uvicorn, httpx), copies the baseline artifact and config, and runs as a non-root user. It does **not** include Torch, the encoder, the dataset or the training scripts, which keeps it small enough for free tiers.

Notes: the free Render plan may spin down after idle time, and its local disk is ephemeral, so the SQLite log and in-memory cache reset on restart/redeploy. Use one worker; see the limits below. This repository has not been deployed here — no Render account was used.

---

## Tests

```bash
pytest -q
```

All 50 tests pass offline with no API keys. They cover:

- **Cache (`tests/test_cache.py`):** exact and close-paraphrase hits, below-threshold misses, proper-noun/number/negation guard blocking, TTL expiry, LRU eviction, replacement of near-duplicates, namespace/parameter isolation, payload copying, clear and stats.
- **Router (`tests/test_router.py`):** domain tags, length rule, baseline artifact loading and scoring, threshold routing, auto fallback, bad-artifact validation, and saved-artifact checks for the shipped baseline and fine-tuned encoder (skipped automatically before those artifacts are trained).
- **Proxy (`tests/test_proxy.py`):** health/models, simple→small and hard→strong routing, exact/paraphrase cache hits without a second provider call, entity-swap miss, generation-parameter scope, cache bypass header, explicit-model passthrough, cache clear, `/stats`, validation errors, provider failure → 502, static pages, and a real `AsyncOpenAI` client call over ASGI with `x-router-cache: HIT` on the second request.

The tests use a synthetic baseline artifact (logit = token count − 8) so routing decisions are deterministic and independent of the trained model.

---

## Where This Breaks and Trade-offs

- **The difficulty label is a weak proxy.** "GPT-4 or Claude-v1 won this Arena pair" is not the same as "this prompt is hard". Conflicting labels on duplicate prompts were dropped, but label noise remains. The balanced test set has only 305 examples, so small accuracy gaps should not be over-read. The router is a demonstration of the method, not a validated predictor of model quality.
- **The fine-tuned encoder lost to a simple baseline and missed the latency target.** On this CPU box it scored 0.534 accuracy / 0.503 AUROC versus 0.603 / 0.532 for the hashed logistic baseline, and took 370 ms p50 / 736 ms p95 per decision versus 0.73 / 2.93 ms. The baseline is ~500× faster at p50 and meets the 25 ms target; the live demo uses it. The encoder was only partially fine-tuned (last 4 layers, max length 96, 2 epochs) because a full fine-tune exceeded 4 GB of RAM. A GPU, full fine-tuning, better labels or a distilled model might change this result; none of that is measured here.
- **The router is conservative.** With the validation-tuned threshold of 0.47, 76.7% of test prompts go to the strong model. That limits routing savings to 21.1% and keeps the routed median latency at strong-model levels. Raising the threshold sends more prompts to the cheap model and lowers cost, but it lowers hard-class recall; lowering it does the reverse. The threshold is a business trade-off, not a fixed truth.
- **The cache is lexical, not a neural semantic cache.** It reliably catches close rewrites: "What is the capital of France?" vs "What's the capital city of France?" scores 0.868 and hits. It misses open paraphrases: "Explain recursion with an example." vs "Explain dynamic programming with an example." scores 0.663 and misses. The guard blocks some dangerous near-misses (France vs Germany: 0.785, different guard; World War I vs II: 0.901, different guard), but it only checks proper nouns, numbers and negations. A generic noun swap can still produce a false hit: "Write a Python function to reverse a string." vs "... reverse a list." scores **0.889** with the same guard and would return the wrong cached answer at the default 0.86 threshold. Mitigations not implemented: a real sentence-embedding model, raising the threshold, or richer anchor checks. This is the biggest correctness risk in the system.
- **Cache hit rate is a property of the workload.** The eval set deliberately contains 16.7% repeat requests. The measured 16.7% hit rate is not a forecast. Real traffic with fewer repeats will save less; exact-duplicate traffic will save more.
- **Quality is not measured on real models here.** Mock answers are deterministic templates; the offline scorer rewards structure and term overlap. The 54.5 vs 51.3 quality gap only tells you that the pipeline scored short template answers lower than structured ones. Run the harness with real endpoints and an LLM judge before making any quality claim. Latency in mock mode is simulated, and the p50 barely moves because most prompts route strong.
- **Cost figures are estimates with assumed prices.** Mock token counts are character-based approximations; prices come from `config/prices.json`. Provider invoices, cached-token discounts, reasoning tokens, retries and rate limits are not modelled.
- **One process only.** The cache lives in Python memory and the request log is a local SQLite file. There is no Redis, no cross-worker sharing and no invalidation when prompts, models or prices change beyond TTL, capacity and parameter scoping. Running multiple uvicorn workers would give each worker a separate cache and create write contention on SQLite. Free hosting adds cold starts and lost data.
- **Not production-hardened.** There is no authentication, authorization, request-size limit beyond the 8,000-character truncation in feature hashing, or rate limiting. `/stats`, `/admin/cache/clear`, `/` and `/dashboard` are public. Put it behind a gateway or restrict access before exposing real keys or real traffic.
- **Limited OpenAI surface.** Text-only chat completions. Streaming, tools/function calling, `n > 1`, vision and audio are rejected or ignored. Explicit-model requests bypass routing and caching. The proxy is not a drop-in replacement for every OpenAI feature.
- **Dataset and environment drift.** The mirror URL and parquet file can change upstream; the SHA-256 above pins the file used here. Package versions are ranges in the requirements files; the exact versions used for these numbers are in `evals/router_metrics.json` (`environment`). Different CPUs and Torch builds will change the encoder latency.

---

## Project structure

```text
.
├── router/
│   ├── app.py             FastAPI app, routes, static mounting
│   ├── service.py         cache → router → provider → cost → log pipeline
│   ├── cache.py           semantic cache (TTL, LRU, guards)
│   ├── classifier.py      baseline, encoder backend, Router.decide
│   ├── domains.py         rule-based domain tags
│   ├── features.py        hashing embeddings, guards, difficulty features
│   ├── providers.py       MockProvider, OpenAICompatibleProvider
│   ├── storage.py         SQLite request log and dashboard summary
│   ├── stats.py           percentile helper
│   ├── config.py          environment settings
│   ├── static/            index.html, dashboard.html, style.css, demo.js, dashboard.js
│   └── __main__.py        `python -m router`
├── scripts/
│   ├── train_router.py    dataset → baselines → encoder → metrics
│   ├── evaluate_router.py saved-artifact test eval + latency
│   └── router_common.py   data, metrics, report helpers
├── evals/
│   ├── prompts.jsonl      120 eval requests with references and key points
│   ├── judge.py           LLM judge + offline proxy scorer
│   ├── run_evals.py       one-command HTTP harness
│   ├── results.md/.json   measured strategy comparison
│   └── router_results.md  measured router comparison (metrics in router_metrics.json)
├── models/router_baseline.json   committed baseline artifact
├── config/prices.json     assumed prices
├── tests/                 cache, router and proxy tests
├── Dockerfile, render.yaml, .dockerignore, .env.example
├── requirements.txt, requirements-dev.txt, requirements-train.txt
└── README.md
```

Training outputs (`artifacts/`), the raw parquet, processed splits and the SQLite database are gitignored. Re-run the training script to recreate the encoder artifact.
