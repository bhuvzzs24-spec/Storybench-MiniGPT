import resource
import sys
from time import perf_counter

import torch
from torch.optim import AdamW

from .model import GPT, GPTConfig
from .train import TrainConfig, optimization_step


def main() -> None:
    wall_start = perf_counter()
    warmup_steps = 5
    timed_seconds = 12
    threads = 4
    config = TrainConfig()
    model_config = GPTConfig(vocab_size=4096, context_length=config.context_length)

    torch.set_num_threads(threads)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = GPT(model_config)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    shape = (config.batch_size, config.context_length)

    for step in range(1, warmup_steps + 1):
        batch = torch.randint(model_config.vocab_size, shape, generator=generator)
        optimization_step(model, optimizer, batch, step)

    losses = []
    start = perf_counter()
    while perf_counter() - start < timed_seconds:
        batch = torch.randint(model_config.vocab_size, shape, generator=generator)
        step = warmup_steps + len(losses) + 1
        losses.append(optimization_step(model, optimizer, batch, step))
    elapsed = perf_counter() - start

    # The last position in each sequence has no next-token target.
    target_count = len(losses) * config.batch_size * (config.context_length - 1)
    targets_per_second = target_count / elapsed
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    parameters = sum(parameter.numel() for parameter in model.parameters())

    print(f"CPU FP32 | {threads} threads | {parameters:,} parameters | batch shape {shape}")
    print(f"{warmup_steps} warm-up steps, {len(losses)} timed steps in {elapsed:.2f} s")
    print(f"{target_count:,} prediction targets at {targets_per_second:,.0f} targets/s")
    print(f"Peak process RSS: {rss_bytes / 2**20:.1f} MiB")
    print(f"Timed cross-entropy: first {losses[0]:.4f}, last {losses[-1]:.4f}, mean {sum(losses) / len(losses):.4f}")
    for token_budget in (1_000_000, 5_000_000):
        print(f"{token_budget:,} prediction targets: {token_budget / targets_per_second / 60:.2f} min")
    print(f"Benchmark wall time after imports: {perf_counter() - wall_start:.2f} s")


if __name__ == "__main__":
    main()
