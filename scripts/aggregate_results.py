#!/usr/bin/env python3
"""Aggregate public benchmark JSON outputs into a flat CSV table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def flatten(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            safe_key = str(key).replace("/", "_").replace(" ", "_")
            flatten(f"{prefix}{safe_key}__", child, out)
    elif isinstance(value, (list, tuple)):
        out[prefix[:-2]] = json.dumps(value, sort_keys=True)
    else:
        out[prefix[:-2]] = value


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def row_from_payload(path: Path, payload: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {"source_path": str(path)}
    if not isinstance(payload, dict):
        row["status"] = "unreadable"
        return row

    row["status"] = payload.get("status", payload.get("lm_eval__status", "ok"))
    row["model_name"] = payload.get("model_name", payload.get("model"))
    row["variant"] = payload.get("variant", payload.get("method"))

    if isinstance(payload.get("perplexity"), dict):
        ppl = payload["perplexity"]
        row["metric_type"] = "ppl"
        row["ppl"] = ppl.get("ppl")
        row["avg_loss"] = ppl.get("avg_loss")
        row["dataset"] = ppl.get("dataset_name")
        row["split"] = ppl.get("split")
        row["seq_len"] = ppl.get("seq_len")
        row["num_supervised_tokens"] = ppl.get("num_supervised_tokens")
    elif "lm_eval_summary" in path.name or "lm_eval" in path.parts:
        row["metric_type"] = "lm_eval"
        flat = payload.get("flat") if isinstance(payload.get("flat"), dict) else {}
        for key, value in flat.items():
            row[str(key)] = value
    elif "tokens_per_sec" in json.dumps(payload) or "disk_size_GB" in payload:
        row["metric_type"] = "runtime"
        row["disk_size_GB"] = payload.get("disk_size_GB")
        latency = payload.get("latency") or {}
        memory = payload.get("memory") or {}
        if isinstance(latency, dict):
            row["decode_tokens_per_sec_mean"] = latency.get("decode_tokens_per_sec_mean")
            row["prefill_p50_ms"] = latency.get("prefill_p50_ms")
        if isinstance(memory, dict):
            row["peak_allocated_gb"] = memory.get("peak_allocated_gb")
            row["resident_mem_after_load_gb"] = memory.get("resident_mem_after_load_gb")
    else:
        row["metric_type"] = "json"

    flat_payload: Dict[str, Any] = {}
    flatten("", payload, flat_payload)
    for key, value in flat_payload.items():
        row.setdefault(key, value)
    return row


def iter_json_files(input_dirs: Iterable[Path]) -> Iterable[Path]:
    for input_dir in input_dirs:
        if input_dir.is_file() and input_dir.suffix.lower() == ".json":
            yield input_dir
        elif input_dir.is_dir():
            yield from sorted(input_dir.rglob("*.json"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate benchmark JSON files into CSV.")
    parser.add_argument("inputs", nargs="+", help="JSON files or directories to scan.")
    parser.add_argument("--output_csv", default="results/benchmark_summary.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = list(iter_json_files(Path(item) for item in args.inputs))
    rows = [row_from_payload(path, load_json(path)) for path in paths]
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: List[str] = []
    for preferred in [
        "metric_type",
        "model_name",
        "variant",
        "status",
        "ppl",
        "avg_loss",
        "dataset",
        "split",
        "seq_len",
        "decode_tokens_per_sec_mean",
        "prefill_p50_ms",
        "disk_size_GB",
        "peak_allocated_gb",
        "source_path",
    ]:
        if any(preferred in row for row in rows):
            fieldnames.append(preferred)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"output_csv": str(output_csv), "num_rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
