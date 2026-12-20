├── evals/
│   ├── prompts.jsonl      161 eval requests with references, key points and cache probe labels
│   ├── judge.py           LLM judge + offline proxy scorer
│   ├── run_evals.py       one-command HTTP harness, cache safety + Pareto sweep
│   ├── sweep_cache_threshold.py  ONNX/hash cache threshold sweep (paraphrase vs false hits)
│   ├── results.md/.json  measured strategy comparison (ONNX encoder with default hash cache)
│   ├── results_onnx_cache.md/.json  measured optional ONNX cache run (ONNX encoder + ONNX cache embedder)
│   ├── cache_threshold_sweep.md/.json  measured cache threshold sweep
│   ├── router_results.md  measured router comparison
│   └── router_metrics.json  raw router metrics, sweeps and latency
