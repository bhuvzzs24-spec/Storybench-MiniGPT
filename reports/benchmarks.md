# Verified CPU benchmarks

Hardware: Apple M2 MacBook Pro, 8 GB unified memory. Native ARM64 Python 3.13.15 and PyTorch 2.14.1. Measurements describe this machine and run.

| Experiment | Observed result |
|---|---|
| Synthetic 2,590,848-parameter FP32 training, batch size 4, context 128, four CPU threads | 5 warm-up steps, 392 timed steps in 12.02 s, 199,136 prediction targets, 16,562 targets/s, 369.2 MiB peak RSS |
| Synthetic cross-entropy, first / last / mean | 8.3395 / 8.3295 / 8.3454 |
| Fiction pretraining, four CPU threads | 19,531 steps, 9,999,872 input tokens in 603.4 s, 17,281 input tokens/s during optimizer updates, 414.3 MiB peak RSS |
| Pretrained plain-text test | 241,203 targets, cross-entropy 4.3009, perplexity 73.76, top-1 23.92%, top-5 44.95% |
| Pretrained plain-text scoring (forward and metrics) | 48,064 targets/s, 9.60 ms median batch latency, 14.00 ms p95 batch latency |
| Pretrained autoregressive generation, five fixed prompts | 665.2 generated tokens/s, median 69.2 ms per 48-token continuation |

Input-token and prediction-target rates have different denominators. The training step consumes 512 input positions and scores 508 next-token targets. See the [frozen instruction-test report](instruction-test.md) for the separate assistant-completion comparison.
