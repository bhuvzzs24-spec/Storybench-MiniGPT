import argparse
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor
from torch.optim import AdamW

from .model import GPT, GPTConfig
from .prepare import read_documents
from .tokenizer import load_tokenizer


@dataclass(frozen=True)
class TrainConfig:
    context_length: int = 128
    batch_size: int = 4
    learning_rate: float = 3e-4
    seed: int = 42
    overfit_one_batch: bool = False

    def __post_init__(self) -> None:
        if self.context_length < 2 or self.batch_size < 1:
            raise ValueError("context length must be at least 2 and batch size must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use --device auto for CPU fallback.")
    return torch.device(requested)


def token_streams(data_dir: Path) -> tuple[int, dict[str, Tensor], dict[str, str]]:
    tokenizer_path = data_dir / "tokenizer.json"
    split_paths = {name: data_dir / f"{name}.jsonl" for name in ("train", "validation")}
    source_hashes = {}
    for path in (tokenizer_path, *split_paths.values()):
        with path.open("rb") as source:
            source_hashes[path.name] = hashlib.file_digest(source, "sha256").hexdigest()

    tokenizer = load_tokenizer(tokenizer_path)
    streams = {}
    for name, path in split_paths.items():
        ids = []
        for document in read_documents(path):
            ids.extend(tokenizer.encode(document["text"]).ids)
        if len(ids) < 2:
            raise ValueError(f"{name} split needs at least two tokens")
        streams[name] = torch.tensor(ids, dtype=torch.long)
    return tokenizer.get_vocab_size(), streams, source_hashes


def windows(tokens: Tensor, length: int, starts: Tensor) -> Tensor:
    return tokens[starts[:, None] + torch.arange(length)]


def sample_batch(tokens: Tensor, config: TrainConfig, generator: torch.Generator) -> Tensor:
    length = min(config.context_length, tokens.numel())
    starts = torch.randint(tokens.numel() - length + 1, (config.batch_size,), generator=generator)
    return windows(tokens, length, starts)


def optimization_step(model: GPT, optimizer: AdamW, batch: Tensor, step: int) -> float:
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(batch, compute_loss=True)
    cross_entropy = loss.item()
    if not math.isfinite(cross_entropy):
        raise RuntimeError(f"non-finite training loss at step {step}")
    loss.backward()
    optimizer.step()
    return cross_entropy


@torch.inference_mode()
def report_metrics(step: int, model: GPT, train_batch: Tensor, validation_batch: Tensor) -> None:
    model.eval()
    _, train_loss = model(train_batch, compute_loss=True)
    _, validation_loss = model(validation_batch, compute_loss=True)
    validation_ce = validation_loss.item()
    try:
        validation_ppl = math.exp(validation_ce)
    except OverflowError:
        validation_ppl = math.inf
    print(
        f"step={step} train_batch_loss={train_loss.item():.4f} "
        f"validation_loss={validation_ce:.4f} validation_perplexity={validation_ppl:.2f}",
        flush=True,
    )
    model.train()


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        torch.save(state, temporary_path)
        temporary_path.replace(path)


def train(
    data_dir: Path,
    checkpoint_path: Path,
    config: TrainConfig,
    *,
    steps: int,
    eval_every: int = 10,
    device_name: str = "auto",
    resume: bool = False,
) -> None:
    if steps < 1 or eval_every < 1:
        raise ValueError("steps and eval frequency must be positive")
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"checkpoint already exists: {checkpoint_path}. Use --resume to continue.")
    device = select_device(device_name)
    vocab_size, streams, data_hashes = token_streams(data_dir)
    model_config = GPTConfig(vocab_size=vocab_size, context_length=config.context_length)
    run_settings = {
        "model_config": asdict(model_config),
        "train_config": asdict(config),
        "data_hashes": data_hashes,
    }

    torch.manual_seed(config.seed)
    sampler = torch.Generator().manual_seed(config.seed)
    model = GPT(model_config).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    start = 0
    if resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["run_settings"] != run_settings:
            raise ValueError("checkpoint settings or prepared data differ from this run")
        start = checkpoint["step"]
        if steps <= start:
            raise ValueError(f"--steps must exceed the checkpoint step ({start})")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        sampler.set_state(checkpoint["sampler_state"])
        torch.set_rng_state(checkpoint["cpu_rng_state"])

    validation = streams["validation"]
    val_length = min(config.context_length, validation.numel())
    last_start = validation.numel() - val_length
    val_starts = torch.linspace(0, last_start, min(config.batch_size, last_start + 1)).long()
    validation_batch = windows(validation, val_length, val_starts).to(device)

    if config.overfit_one_batch:
        fixed_sampler = torch.Generator().manual_seed(config.seed)
        fixed_batch = sample_batch(streams["train"], config, fixed_sampler).to(device)
    else:
        fixed_batch = None

    print(f"device={device} mps_available={torch.backends.mps.is_available()} start_step={start}", flush=True)
    model.train()
    if fixed_batch is not None:
        report_metrics(start, model, fixed_batch, validation_batch)
    for step in range(start + 1, steps + 1):
        batch = fixed_batch
        if batch is None:
            batch = sample_batch(streams["train"], config, sampler).to(device)
        optimization_step(model, optimizer, batch, step)

        if step % eval_every == 0 or step == steps:
            report_metrics(step, model, batch, validation_batch)
            save_checkpoint(
                checkpoint_path,
                {
                    "step": step,
                    "run_settings": run_settings,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "sampler_state": sampler.get_state(),
                    "cpu_rng_state": torch.get_rng_state(),
                },
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tiny GPT on prepared local data.")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, required=True, help="total optimizer steps, including any resumed steps")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args()
    try:
        config = TrainConfig(
            context_length=args.context_length,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            overfit_one_batch=args.overfit_one_batch,
        )
        train(
            args.data_dir,
            args.checkpoint,
            config,
            steps=args.steps,
            eval_every=args.eval_every,
            device_name=args.device,
            resume=args.resume,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
