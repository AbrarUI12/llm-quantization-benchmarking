# Methodology Notes

This harness measures model behavior rather than implementing a quantizer. Suggested workflow:

1. Run base model PPL, runtime, and lm-eval tasks.
2. Run the same evaluations for a public quantized-loading baseline or an externally produced quantized checkpoint.
3. Aggregate JSON outputs into CSV.
4. Plot comparable metrics such as PPL, throughput, disk footprint, and peak memory.
5. Report commands, seeds, model names, dataset splits, sequence lengths, and limits with every table.

Do not add private quantization logic, unpublished thresholds, local checkpoints, credentials, or raw logs to this public folder.
