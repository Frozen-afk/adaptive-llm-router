#!/usr/bin/env python3
"""Export the fine-tuned router encoder to ONNX and dynamically quantize it to INT8.

    python scripts/export_router_onnx.py

Reads artifacts/router_deberta/ (trained by scripts/train_router.py), writes
model.onnx (float32) and model_int8.onnx (dynamic INT8 weights), then records
sizes/timings in artifacts/router_deberta/onnx_export.json. Requires
requirements-train.txt or requirements-onnx.txt plus the exported model files
are not committed (artifacts/ is git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from router.classifier import encode_texts_head_tail  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "artifacts" / "router_deberta")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-quantize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir: Path = args.model_dir
    if not model_dir.exists():
        raise SystemExit(f"Missing model directory {model_dir}. Run scripts/train_router.py first.")
    metrics_path = model_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    max_length = int(metrics.get("transformer", {}).get("max_length", 256))

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("ONNX export needs torch and transformers (requirements-train.txt).") from exc

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).float().eval()

    class LogitsWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = LogitsWrapper(model).eval()
    dummy = encode_texts_head_tail(tokenizer, ["How do I reverse a list in Python?"], max_length)
    inputs = (
        torch.tensor(dummy["input_ids"], dtype=torch.long),
        torch.tensor(dummy["attention_mask"], dtype=torch.long),
    )
    fp32_path = model_dir / "model.onnx"
    export_start = time.perf_counter()
    export_kwargs = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, inputs, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, inputs, str(fp32_path), **export_kwargs)
    export_seconds = time.perf_counter() - export_start
    print(f"[onnx] exported {fp32_path.name}: {fp32_path.stat().st_size / 1e6:.1f} MB in {export_seconds:.1f}s", flush=True)

    int8_path = model_dir / "model_int8.onnx"
    quantize_seconds = 0.0
    if not args.skip_quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_start = time.perf_counter()
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        quantize_seconds = time.perf_counter() - quantize_start
        print(
            f"[onnx] quantized {int8_path.name}: {int8_path.stat().st_size / 1e6:.1f} MB in {quantize_seconds:.1f}s",
            flush=True,
        )

    document = {
        "onnxruntime": _version("onnxruntime"),
        "opset": args.opset,
        "max_length": max_length,
        "input_names": ["input_ids", "attention_mask"],
        "fp32_file": fp32_path.name,
        "fp32_bytes": fp32_path.stat().st_size,
        "int8_file": int8_path.name if int8_path.exists() else None,
        "int8_bytes": int8_path.stat().st_size if int8_path.exists() else None,
        "quantization": "dynamic INT8 weights (QInt8, per-channel)" if int8_path.exists() else "none",
        "export_seconds": round(export_seconds, 2),
        "quantize_seconds": round(quantize_seconds, 2),
    }
    (model_dir / "onnx_export.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"[done] wrote {model_dir / 'onnx_export.json'}", flush=True)


def _version(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except ImportError:
        return "not installed"


if __name__ == "__main__":
    main()
