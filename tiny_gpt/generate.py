import argparse
import hashlib
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import Tensor

from .model import GPT, GPTConfig
from .tokenizer import BOS, EOS, load_tokenizer


def load_inference(checkpoint_path: Path, tokenizer_path: Path) -> tuple[GPT, Tokenizer]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    settings = checkpoint["run_settings"]
    with tokenizer_path.open("rb") as source:
        actual_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if actual_hash != settings["data_hashes"]["tokenizer.json"]:
        raise ValueError("tokenizer does not match the checkpoint")

    tokenizer = load_tokenizer(tokenizer_path)
    config = GPTConfig(**settings["model_config"])
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match the model")
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), tokenizer


def sample_token(
    logits: Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: torch.Generator | None,
) -> int:
    if temperature == 0:
        return logits.argmax().item()

    if top_k is not None:
        logits, indices = logits.topk(top_k)
    else:
        indices = torch.arange(logits.numel(), device=logits.device)
    scale = max(temperature, torch.finfo(logits.dtype).tiny)
    logits = (logits - logits.max()) / scale
    if top_p is not None and top_p < 1:
        logits, order = logits.sort(descending=True)
        indices = indices[order]
        probabilities = logits.softmax(dim=0)
        cutoff = probabilities.cumsum(dim=0) >= top_p
        # Keep the first token that reaches the probability threshold.
        remove = torch.cat((cutoff.new_zeros(1), cutoff[:-1]))
        probabilities = probabilities.masked_fill(remove, 0)
    else:
        probabilities = logits.softmax(dim=0)

    sampled = torch.multinomial(probabilities, 1, generator=generator)
    return indices[sampled].item()


@torch.inference_mode()
def generate(
    model: GPT,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    eos_id: int,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
) -> list[int]:
    """Return continuation IDs, stopping at EOS and excluding it from the result."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token")
    if top_k is not None and not 1 <= top_k <= model.config.vocab_size:
        raise ValueError("top_k must be between 1 and the vocabulary size")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")
    if temperature is None:
        temperature = 1.0 if top_k is not None or top_p is not None else 0.0
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be nonnegative and finite")
    if temperature == 0 and (top_k is not None or top_p is not None):
        raise ValueError("top-k and top-p require a positive temperature")

    model.eval()
    device = model.token_embedding.weight.device
    generator = None
    if temperature > 0 and seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    context_length = model.config.context_length
    context = prompt_ids[-context_length:]
    generated = []
    for _ in range(max_new_tokens):
        input_ids = torch.tensor([context], dtype=torch.long, device=device)
        logits, _ = model(input_ids)
        token = sample_token(logits[0, -1], temperature, top_k, top_p, generator)
        if token == eos_id:
            break
        generated.append(token)
        context = (context + [token])[-context_length:]
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a local Tiny GPT checkpoint on CPU.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, help="0 for greedy; positive for sampling")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        model, tokenizer = load_inference(args.checkpoint, args.tokenizer)
        prompt_ids = [tokenizer.token_to_id(BOS), *tokenizer.encode(args.prompt, add_special_tokens=False).ids]
        continuation = generate(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            eos_id=tokenizer.token_to_id(EOS),
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        print(tokenizer.decode(continuation))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
