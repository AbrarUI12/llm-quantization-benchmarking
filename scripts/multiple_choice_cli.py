#!/usr/bin/env python3
"""Run small local multiple-choice evaluations without lm-eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    from .benchmark_utils import load_model_and_tokenizer, resolve_device, resolve_dtype, set_seed, unload_model
    from .multiple_choice_eval import run_mmlu_eval, run_zero_shot_suite
except ImportError:
    from benchmark_utils import load_model_and_tokenizer, resolve_device, resolve_dtype, set_seed, unload_model  # type: ignore
    from multiple_choice_eval import run_mmlu_eval, run_zero_shot_suite  # type: ignore


def split_csv(value: str) -> List[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local MMLU/ARC/PIQA-style evaluation.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--task", choices=["mmlu", "zero_shot"], default="zero_shot")
    parser.add_argument("--zero_shot_tasks", default="arc_easy,piqa")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max_examples", type=int, default=16)
    parser.add_argument("--mmlu_split", default="test")
    parser.add_argument("--mmlu_max_subjects", type=int, default=4)
    parser.add_argument("--mmlu_max_examples_per_subject", type=int, default=4)
    parser.add_argument("--output", default="results/multiple_choice_eval.json")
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
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.task == "mmlu":
            payload = run_mmlu_eval(
                model,
                tokenizer,
                str(output),
                device=device,
                split=args.mmlu_split,
                max_subjects=args.mmlu_max_subjects,
                max_examples_per_subject=args.mmlu_max_examples_per_subject,
            )
        else:
            tasks: List[Dict[str, Any]] = [
                {"name": name, "split": args.split, "max_examples": args.max_examples}
                for name in split_csv(args.zero_shot_tasks)
            ]
            payload = run_zero_shot_suite(
                model,
                tokenizer,
                str(output),
                device=device,
                tasks=tasks,
                default_max_examples=args.max_examples,
                default_split=args.split,
            )
        print(json.dumps({"output": str(output), "summary": payload}, indent=2, sort_keys=True))
        return 0
    finally:
        unload_model(model, tokenizer)


if __name__ == "__main__":
    raise SystemExit(main())
