#!/usr/bin/env python3
"""Create simple comparison figures from an aggregated benchmark CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_METRICS = [
    "ppl",
    "decode_tokens_per_sec_mean",
    "prefill_p50_ms",
    "disk_size_GB",
    "peak_allocated_gb",
]


def safe_float(value: object) -> Optional[float]:
    try:
        if value in {None, "", "NA", "nan"}:
            return None
        return float(value)
    except Exception:
        return None


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def row_label(row: Dict[str, str]) -> str:
    model = row.get("model_name") or Path(row.get("source_path", "run")).stem
    variant = row.get("variant") or row.get("metric_type") or "run"
    return f"{model}\n{variant}"


def plot_metric(rows: List[Dict[str, str]], metric: str, out_dir: Path) -> Optional[Path]:
    labels: List[str] = []
    values: List[float] = []
    for row in rows:
        value = safe_float(row.get(metric))
        if value is None:
            continue
        labels.append(row_label(row))
        values.append(value)

    if not values:
        return None

    width = max(6.0, min(18.0, 0.8 * len(values) + 3.0))
    fig, ax = plt.subplots(figsize=(width, 4.5))
    ax.bar(range(len(values)), values, color="#3B82F6")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_title(metric)
    ax.set_ylabel(metric)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{metric}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot selected metrics from benchmark_summary.csv.")
    parser.add_argument("--input_csv", default="results/benchmark_summary.csv")
    parser.add_argument("--output_dir", default="figures")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS), help="Comma-separated CSV columns to plot.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_rows(Path(args.input_csv))
    metrics = [item.strip() for item in str(args.metrics).split(",") if item.strip()]
    created = []
    for metric in metrics:
        path = plot_metric(rows, metric, Path(args.output_dir))
        if path is not None:
            created.append(str(path))
    print(json.dumps({"created": created, "num_rows": len(rows)}, indent=2))
    return 0 if created else 1


if __name__ == "__main__":
    raise SystemExit(main())
