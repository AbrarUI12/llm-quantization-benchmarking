# Public LLM Benchmarking Harness

A lightweight, public-safe benchmarking harness for evaluating base and
quantized open-weight language models. This repository focuses on model
evaluation, reproducible experiment settings, summary-level result processing,
and simple analysis plots.

This folder was separated from a private SEQ research codebase. The unpublished
SEQ algorithm implementation is intentionally excluded. No entropy allocation
logic, private thresholds, compression internals, calibration policies, model
weights, checkpoints, raw private logs, or credentials are included.

## What This Demonstrates

- Python command-line tooling for model evaluation.
- PyTorch and Hugging Face-style causal language model loading.
- Perplexity evaluation on public text datasets.
- EleutherAI `lm-evaluation-harness` integration and result normalization.
- Runtime, throughput, CUDA memory, and footprint measurement.
- Local multiple-choice evaluation helpers for small MMLU, ARC, and PIQA-style probes.
- CSV/JSON result aggregation for reproducible comparisons.
- Matplotlib plotting for benchmark summaries.
- Privacy-conscious public release hygiene.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── PUBLIC_EXPORT_REPORT.md
├── configs/
│   ├── public_smoke.yaml
│   └── public_standard_example.yaml
├── docs/
│   └── methodology.md
├── figures/
│   └── README.md
├── notebooks/
│   └── README.md
├── results/
│   ├── README.md
│   ├── benchmark_summary_schema_example.csv
│   └── lm_eval_summary_schema_example.json
└── scripts/
    ├── aggregate_results.py
    ├── benchmark_utils.py
    ├── lm_eval_runner.py
    ├── multiple_choice_cli.py
    ├── multiple_choice_eval.py
    ├── plot_results.py
    ├── ppl_eval.py
    └── runtime_eval.py
```

## Quickstart

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Example Commands

The examples below use small public models and small limits. They are intended
as smoke tests and command templates, not final benchmark settings.

Run proxy perplexity on WikiText-2:

```bash
python -m scripts.ppl_eval \
  --model sshleifer/tiny-gpt2 \
  --device auto \
  --dtype float32 \
  --ppl_mode proxy \
  --ppl_dataset wikitext2 \
  --ppl_split validation \
  --ppl_seq_len 128 \
  --ppl_max_examples 8 \
  --output_dir results/ppl
```

Measure runtime and memory:

```bash
python -m scripts.runtime_eval \
  --model sshleifer/tiny-gpt2 \
  --device auto \
  --dtype float32 \
  --warmup_runs 1 \
  --measured_runs 3 \
  --max_new_tokens 16 \
  --output_dir results/runtime
```

Run a tiny `lm-eval` smoke:

```bash
python -m scripts.lm_eval_runner \
  --model sshleifer/tiny-gpt2 \
  --tasks hellaswag \
  --limit 5 \
  --num_fewshot 0 \
  --batch_size 1 \
  --device cpu \
  --dtype float32 \
  --output_dir results/lm_eval
```

Run local multiple-choice probes:

```bash
python -m scripts.multiple_choice_cli \
  --model sshleifer/tiny-gpt2 \
  --device auto \
  --dtype float32 \
  --task zero_shot \
  --zero_shot_tasks arc_easy,piqa \
  --max_examples 8 \
  --output results/multiple_choice_eval.json
```

Aggregate JSON outputs and create plots:

```bash
python -m scripts.aggregate_results results --output_csv results/benchmark_summary.csv
python -m scripts.plot_results --input_csv results/benchmark_summary.csv --output_dir figures
```

## Quantized Baseline Note

This public harness can evaluate externally produced quantized checkpoints or
generic public Hugging Face loading baselines. For example, on a CUDA machine:

```bash
python -m scripts.ppl_eval \
  --model facebook/opt-125m \
  --device cuda \
  --dtype float16 \
  --load_in_4bit \
  --ppl_mode proxy \
  --ppl_seq_len 128 \
  --ppl_max_examples 16
```

This uses public Hugging Face and bitsandbytes loading paths only. It is not the
private SEQ algorithm.

## Results

`results/` contains schema-only examples:

- `benchmark_summary_schema_example.csv` shows the aggregate table shape.
- `lm_eval_summary_schema_example.json` shows normalized `lm-eval` output shape.

These files are examples, not observed benchmark results. Real public results
should be regenerated from public commands and manually reviewed before upload.

## Limitations And Privacy

- No private SEQ method implementation is included.
- No model weights, checkpoints, caches, or raw private experiment logs are included.
- Example commands may download public models or datasets if you run them.
- Gated models require your own Hugging Face access and should not be committed.
- Full perplexity and `lm-eval` runs can be slow; start with the smoke config.

See `PUBLIC_EXPORT_REPORT.md` for the release audit and manual-review checklist.
