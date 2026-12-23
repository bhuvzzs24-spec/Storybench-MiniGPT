"""Run bounded CPU pretraining on the prepared fiction splits."""

import argparse
import json
import math
import resource
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch.optim import AdamW

from .model import GPT, GPTConfig
from .train import TrainConfig, optimization_step, sample_batch, save_checkpoint, token_streams, windows


@torch.inference_mode()
def validation_loss(model, batches):
    model.eval()
    losses = [model(batch, compute_loss=True)[1].item() for batch in batches]
    model.train()
    return sum(losses) / len(losses)


def pretrain(args):
    started = perf_counter()
    stop_updates_at = started + args.max_seconds - min(5, args.max_seconds / 10)
    config = TrainConfig()
    tokens_per_step = config.batch_size * config.context_length
    max_steps = args.max_tokens // tokens_per_step
    latest = args.run_dir / "latest.pt"
    best_path = args.run_dir / "best.pt"
    tokenizer_path = args.run_dir / "tokenizer.json"
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    sampler = torch.Generator().manual_seed(config.seed)
    vocab, streams, hashes = token_streams(args.data_dir)
    if vocab != 4096 or min(stream.numel() for stream in streams.values()) < config.context_length:
        raise ValueError("pretraining requires a 4,096-token tokenizer and two full-length streams")
    model_config = GPTConfig(vocab_size=vocab, context_length=config.context_length)
    model = GPT(model_config)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    validation = streams["validation"]
    last_start = validation.numel() - config.context_length
    window_count = min(args.val_batches * config.batch_size, last_start + 1)
    positions = torch.linspace(0, last_start, window_count).long()
    batches = windows(validation, config.context_length, positions).split(config.batch_size)
    # Use equal-sized validation batches so each target receives equal weight.
    batches = tuple(batch for batch in batches if batch.shape[0] == config.batch_size) or batches
    settings = {
        "model_config": asdict(model_config),
        "train_config": asdict(config),
        "data_hashes": hashes,
        "validation_windows": sum(len(batch) for batch in batches),
        "eval_every": args.eval_every,
        "patience": args.patience,
    }

    step = best_step = regressions = 0
    best_loss = math.inf
    if args.resume:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        if checkpoint["run_settings"] != settings:
            raise ValueError("checkpoint settings or prepared data differ from this run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        sampler.set_state(checkpoint["sampler_state"])
        torch.set_rng_state(checkpoint["cpu_rng_state"])
        step = checkpoint["step"]
        best_step = checkpoint["best_step"]
        best_loss = checkpoint["best_loss"]
        regressions = checkpoint["regressions"]
        if step >= max_steps:
            raise ValueError("token budget must exceed the resumed token count")
    else:
        args.run_dir.mkdir(parents=True)
        shutil.copyfile(args.data_dir / "tokenizer.json", tokenizer_path)

    interval_losses = []
    update_seconds = 0.0
    cumulative_updates = 0
    with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
        while True:
            if not args.resume or interval_losses:
                val = validation_loss(model, batches)
                is_best = val < best_loss
                if is_best:
                    best_loss, best_step = val, step
                regressions = regressions + 1 if val > best_loss + 0.005 else 0
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                peak_mib = rss / (2**20 if sys.platform == "darwin" else 1024)
                row = {
                    "step": step,
                    "processed_tokens": step * tokens_per_step,
                    "train_loss": sum(interval_losses) / len(interval_losses) if interval_losses else None,
                    "validation_loss": val,
                    "perplexity": math.exp(val),
                    "tokens_per_second": cumulative_updates * tokens_per_step / update_seconds if update_seconds else None,
                    "elapsed_seconds": perf_counter() - started,
                    "peak_rss_mib": peak_mib,
                    "best_step": best_step,
                    "regressions": regressions,
                }
                state = {
                    "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "run_settings": settings, "sampler_state": sampler.get_state(),
                    "cpu_rng_state": torch.get_rng_state(),
                    "best_step": best_step, "best_loss": best_loss, "regressions": regressions,
                }
                if is_best:
                    save_checkpoint(best_path, state)
                save_checkpoint(latest, state)
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()

            if step >= max_steps:
                reason = "token_budget"
                break
            if regressions >= args.patience:
                reason = "validation_deterioration"
                break
            if perf_counter() >= stop_updates_at:
                reason = "time_budget"
                break

            interval_losses.clear()
            update_start = perf_counter()
            for _ in range(min(args.eval_every - step % args.eval_every, max_steps - step)):
                if perf_counter() >= stop_updates_at:
                    break
                step += 1
                batch = sample_batch(streams["train"], config, sampler)
                interval_losses.append(optimization_step(model, optimizer, batch, step))
            update_seconds += perf_counter() - update_start
            cumulative_updates += len(interval_losses)
            args.resume = False

    summary = {
        "stop_reason": reason, "step": step, "processed_tokens": step * tokens_per_step,
        "best_step": best_step, "best_validation_loss": best_loss,
        "elapsed_seconds": perf_counter() - started,
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--max-tokens", type=int, default=10_000_000)
    parser.add_argument("--max-seconds", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=600)
    parser.add_argument("--val-batches", type=int, default=64)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not (512 <= args.max_tokens <= 10_000_000 and 1 <= args.max_seconds <= 1200):
        parser.error("limits must be 512–10,000,000 tokens and 1–1,200 seconds")
    if min(args.eval_every, args.val_batches, args.patience) < 1:
        parser.error("evaluation interval, validation batches, and patience must be positive")
    pretrain(args)


if __name__ == "__main__":
    main()
