├── evals/
│   ├── prompts.jsonl      161 eval requests with references, key points and cache probe labels
│   ├── judge.py           LLM judge + offline proxy scorer
│   ├── run_evals.py       one-command HTTP harness, cache safety + Pareto sweep
│   ├── sweep_cache_threshold.py  ONNX/hash cache threshold sweep (paraphrase vs false hits)
│   ├── results.md/.json  measured strategy comparison (ONNX router, default hash cache, threshold 0.6311)
│   ├── results_onnx_cache.md/.json  measured ONNX router + ONNX cache embedder run (cache threshold 0.78)
│   ├── cache_threshold_sweep.md/.json  measured ONNX cache threshold sweep (recommended 0.78)
│   ├── router_results.md  measured router comparison
│   └── router_metrics.json  raw router metrics, sweeps and latency

The README still points to the measured ONNX numbers for now.
