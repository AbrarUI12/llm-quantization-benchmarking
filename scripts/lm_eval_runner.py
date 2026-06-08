#!/usr/bin/env python3
"""Small public wrapper around EleutherAI lm-evaluation-harness."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def split_csv(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def detect_lm_eval_cli(timeout_sec: int = 20) -> Optional[List[str]]:
    candidates: List[List[str]] = [[sys.executable, "-m", "lm_eval"]]
    for exe_name in ("lm_eval", "lm-eval"):
        exe = shutil.which(exe_name)
        if exe:
            candidates.append([exe])
            if exe_name == "lm-eval":
                candidates.append([exe, "run"])

    seen = set()
    for command in candidates:
        key = tuple(command)
        if key in seen:
            continue
        seen.add(key)
        try:
            result = subprocess.run(
                command + ["--help"],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except Exception:
            continue
        if result.returncode == 0:
            return command
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalize_metric_key(metric: str) -> str:
    return metric.split(",", 1)[0].strip()


def extract_results(raw: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    results = raw.get("results", {})
    if not isinstance(results, dict):
        return {}
    normalized: Dict[str, Dict[str, Any]] = {}
    for task_name, task_payload in results.items():
        if not isinstance(task_payload, dict):
            continue
        metrics: Dict[str, Any] = {}
        for metric_name, value in task_payload.items():
            if _is_number(value):
                key = _normalize_metric_key(str(metric_name))
                if key:
                    metrics[key] = value
        normalized[str(task_name)] = metrics
    return normalized


def flatten_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {
        "lm_eval__status": summary.get("status"),
        "lm_eval__reason": summary.get("reason"),
        "lm_eval__tasks": ",".join(summary.get("tasks", []) or []),
    }
    results = summary.get("results") or {}
    if not isinstance(results, dict):
        return flat
    for task_name, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        safe_task = str(task_name).replace("/", "_")
        for metric_name, value in metrics.items():
            if _is_number(value):
                safe_metric = str(metric_name).replace("/", "_")
                flat[f"lm_eval__{safe_task}__{safe_metric}"] = value
    return flat


def model_args_string(
    model_name_or_path: str,
    tokenizer_name_or_path: Optional[str],
    dtype: Optional[str],
    extra_args: Dict[str, Any],
) -> str:
    args: Dict[str, Any] = {"pretrained": model_name_or_path}
    if tokenizer_name_or_path and tokenizer_name_or_path != model_name_or_path:
        args["tokenizer"] = tokenizer_name_or_path
    if dtype:
        args["dtype"] = dtype
    args.update(extra_args or {})

    parts: List[str] = []
    for key, value in args.items():
        if value is None:
            continue
        if isinstance(value, bool):
            value = "True" if value else "False"
        parts.append(f"{key}={value}")
    return ",".join(parts)


def load_best_raw_json(output_path: Path) -> Dict[str, Any]:
    candidates: List[Path] = []
    if output_path.is_file():
        candidates.append(output_path)
    if output_path.exists() and output_path.is_dir():
        candidates.extend(sorted(output_path.rglob("*.json")))
    if output_path.suffix.lower() == ".json":
        candidates.extend(sorted(output_path.parent.glob(f"{output_path.stem}*.json")))
    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict) and "results" in payload:
            return payload
    return {}


def parse_key_value(items: Optional[List[str]]) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for item in items or []:
        key, sep, value = str(item).partition("=")
        if sep and key.strip():
            parsed[key.strip()] = value.strip()
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lm-evaluation-harness and normalize results.")
    parser.add_argument("--model", required=True, help="Hugging Face model name or local path.")
    parser.add_argument("--tokenizer", default=None, help="Optional tokenizer name or path.")
    parser.add_argument("--tasks", default="hellaswag", help="Comma-separated lm-eval task list.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--batch_size", default="1")
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--limit", default=None)
    parser.add_argument("--model_backend", default="hf")
    parser.add_argument("--extra_model_arg", action="append", default=[], help="Extra model arg as key=value. May be repeated.")
    parser.add_argument("--log_samples", action="store_true")
    parser.add_argument("--apply_chat_template", action="store_true")
    parser.add_argument("--use_cache", default=None)
    parser.add_argument("--output_dir", default="results/lm_eval")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_output_path = output_dir / "lm_eval_raw.json"

    cli = detect_lm_eval_cli()
    if cli is None:
        summary = {
            "status": "error",
            "reason": "lm_eval_not_installed",
            "tasks": split_csv(args.tasks),
            "results": {},
            "requested": True,
        }
        summary["flat"] = flatten_summary(summary)
        (output_dir / "lm_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 1

    task_list = split_csv(args.tasks) or ["hellaswag"]
    command: List[str] = list(cli) + [
        "--model",
        str(args.model_backend),
        "--model_args",
        model_args_string(args.model, args.tokenizer, args.dtype, parse_key_value(args.extra_model_arg)),
        "--tasks",
        ",".join(task_list),
        "--device",
        str(args.device),
        "--batch_size",
        str(args.batch_size),
        "--num_fewshot",
        str(args.num_fewshot),
        "--output_path",
        str(raw_output_path),
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.log_samples:
        command.append("--log_samples")
    if args.apply_chat_template:
        command.append("--apply_chat_template")
    if args.use_cache:
        command.extend(["--use_cache", str(args.use_cache)])

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    (output_dir / "lm_eval_command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
    (output_dir / "lm_eval_stdout.txt").write_text(result.stdout or "", encoding="utf-8")
    (output_dir / "lm_eval_stderr.txt").write_text(result.stderr or "", encoding="utf-8")

    raw = load_best_raw_json(raw_output_path)
    raw.setdefault("process", {})
    raw["process"].update({"returncode": result.returncode})
    results = extract_results(raw)
    status = "ok" if result.returncode == 0 and results else "error"
    reason = None if status == "ok" else (result.stderr or result.stdout or "lm_eval_no_numeric_metrics").strip()
    summary = {
        "status": status,
        "reason": reason,
        "backend": args.model_backend,
        "tasks": task_list,
        "num_fewshot": args.num_fewshot,
        "limit": args.limit,
        "results": results,
        "requested": True,
        "command": " ".join(command),
    }
    summary["flat"] = flatten_summary(summary)
    (output_dir / "lm_eval_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    (output_dir / "lm_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "lm_eval_status.json").write_text(
        json.dumps({"status": status, "reason": reason, "tasks": task_list}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
