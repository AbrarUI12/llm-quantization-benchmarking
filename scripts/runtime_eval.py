#!/usr/bin/env python3
"""Measure latency, CUDA memory, and model footprint for public baselines."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

try:
    from .benchmark_utils import (
        build_bench_summary,
        count_model_parameters,
        estimate_fp16_size,
        load_model_and_tokenizer,
        now_timestamp,
        resolve_device,
        resolve_dtype,
        sanitize_name,
        set_seed,
        summarize_model_disk_footprint,
        unload_model,
    )
except ImportError:
    from benchmark_utils import (  # type: ignore
        build_bench_summary,
        count_model_parameters,
        estimate_fp16_size,
        load_model_and_tokenizer,
        now_timestamp,
        resolve_device,
        resolve_dtype,
        sanitize_name,
        set_seed,
        summarize_model_disk_footprint,
        unload_model,
    )


def _stats(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
    }


def latency_memory_test(
    model: torch.nn.Module,
    tokenizer,
    *,
    device: str,
    prompt: str,
    max_new_tokens: int,
    warmup_runs: int,
    measured_runs: int,
) -> Dict[str, Any]:
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    prompt_length = int(inputs["input_ids"].shape[1])

    def sync() -> None:
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    prefill_times: List[float] = []
    decode_times: List[float] = []
    tokens_per_sec: List[float] = []
    resident_mem = None
    resident_reserved = None

    with torch.no_grad():
        for _ in range(max(0, int(warmup_runs))):
            _ = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            _ = model(**inputs)

        if device.startswith("cuda"):
            sync()
            resident_mem = int(torch.cuda.memory_allocated())
            resident_reserved = int(torch.cuda.memory_reserved())
            torch.cuda.reset_peak_memory_stats()

        for _ in range(max(1, int(measured_runs))):
            sync()
            start = time.perf_counter()
            _ = model(**inputs)
            sync()
            prefill = time.perf_counter() - start

            sync()
            start = time.perf_counter()
            _ = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            sync()
            total = time.perf_counter() - start
            decode = max(total - prefill, 0.0)
            prefill_times.append(prefill)
            decode_times.append(decode)
            tokens_per_sec.append(max_new_tokens / max(decode, 1e-8))

    peak_mem = None
    extra_peak = None
    if device.startswith("cuda"):
        sync()
        peak_mem = int(torch.cuda.max_memory_allocated())
        if resident_mem is not None:
            extra_peak = max(peak_mem - int(resident_mem), 0)

    return {
        "prompt_length": prompt_length,
        "max_new_tokens": max_new_tokens,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "prefill_sec": _stats(prefill_times),
        "decode_sec": _stats(decode_times),
        "tokens_per_sec": _stats(tokens_per_sec),
        "peak_allocated_bytes": peak_mem,
        "resident_mem_after_load_bytes": resident_mem,
        "resident_reserved_after_load_bytes": resident_reserved,
        "extra_peak_over_resident_bytes": extra_peak,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure public model runtime and footprint.")
    parser.add_argument("--model", required=True, help="Hugging Face model name or local model path.")
    parser.add_argument("--device", default="auto", help="auto|cuda|cuda:0|cpu")
    parser.add_argument("--dtype", default="float16", help="float16|bfloat16|float32")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--prompt", default="Explain language model quantization in one sentence.")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--warmup_runs", type=int, default=1)
    parser.add_argument("--measured_runs", type=int, default=3)
    parser.add_argument("--effective_bits_per_param", type=float, default=None)
    parser.add_argument("--output_dir", default="results/runtime")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    set_seed(args.seed)

    model = None
    tokenizer = None
    try:
        model, tokenizer = load_model_and_tokenizer(
            args.model,
            device,
            dtype,
            trust_remote_code=bool(args.trust_remote_code),
            load_in_4bit=bool(args.load_in_4bit),
            load_in_8bit=bool(args.load_in_8bit),
        )
        latency = latency_memory_test(
            model,
            tokenizer,
            device=device,
            prompt=args.prompt,
            max_new_tokens=int(args.max_new_tokens),
            warmup_runs=int(args.warmup_runs),
            measured_runs=int(args.measured_runs),
        )
        model_path = Path(args.model)
        if model_path.is_dir():
            size_info = summarize_model_disk_footprint(str(model_path))
        else:
            size_info = estimate_fp16_size(count_model_parameters(model))
        summary = build_bench_summary(
            size_info=size_info,
            ppl_info={"ppl": None, "status": "not_run"},
            latency_info=latency,
            memory_info=latency,
            effective_bits_per_param=args.effective_bits_per_param,
            notes=["No private quantization implementation is included."],
        )
        summary.update(
            {
                "model_name": args.model,
                "variant": "bnb_4bit" if args.load_in_4bit else ("bnb_8bit" if args.load_in_8bit else "base"),
                "dtype": str(dtype).replace("torch.", ""),
                "device": device,
                "seed": args.seed,
            }
        )

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{now_timestamp()}__{sanitize_name(args.model)}__runtime.json"
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"summary_path": str(out_path), "summary": summary}, indent=2, sort_keys=True))
        return 0
    finally:
        unload_model(model, tokenizer)


if __name__ == "__main__":
    raise SystemExit(main())
