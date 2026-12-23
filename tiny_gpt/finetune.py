"""Supervised continuation training on the fiction train and validation splits."""

import argparse
import hashlib
import json
import math
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.optim import AdamW

from .generate import generate, load_inference
from .prepare import read_documents
from .tokenizer import BOS, EOS, PAD
from .train import save_checkpoint

IGNORE = -100
SEED = 42
PROMPTS = (
    "A seamstress found a compass sewn into the lining of a coat.",
    "At the deserted station, a porter heard his name announced over the loudspeaker.",
    "Nora opened her father's ledger and found a receipt dated tomorrow.",
)


@dataclass(frozen=True)
class Example:
    story_id: str
    user: str
    assistant: str
    ends_story: bool


def continuation_instruction(excerpt):
    return f"Continue this short story:\n\n{excerpt}"


def examples_from_documents(documents):
    examples = []
    for document in documents:
        words = list(re.finditer(r"\S+", document["text"]))
        if len(words) < 30:
            continue
        last = max(0, len(words) - 50)
        for start in sorted({last * index // 11 for index in range(12)}):
            boundary = start + 18
            end = min(boundary + 32, len(words))
            text = document["text"]
            prefix = text[words[start].start() : words[boundary - 1].end()]
            completion = text[words[boundary].start() : words[end - 1].end()]
            examples.append(Example(document["id"], continuation_instruction(prefix), completion, end == len(words)))
    return examples


def prompt_ids(tokenizer, user):
    text = f"User: {user}\n\nAssistant:\n"
    return [tokenizer.token_to_id(BOS), *tokenizer.encode(text, add_special_tokens=False).ids]


def filter_examples(tokenizer, examples, context_length):
    return [example for example in examples if len(prompt_ids(tokenizer, example.user)) <= context_length - 15]


def encode_example(tokenizer, example, context_length):
    prefix = prompt_ids(tokenizer, example.user)
    available = context_length + 1 - len(prefix)
    if available < 1:
        raise ValueError("instruction leaves no room for completion tokens")
    completion = tokenizer.encode(example.assistant, add_special_tokens=False).ids
    if example.ends_story:
        completion.append(tokenizer.token_to_id(EOS))
    completion = completion[:available]
    inputs = (prefix + completion)[:-1]
    targets = [IGNORE] * (len(prefix) - 1) + completion
    return inputs, targets


def collate(examples, pad_id):
    length = max(len(inputs) for inputs, _ in examples)
    return (
        torch.tensor([inputs + [pad_id] * (length - len(inputs)) for inputs, _ in examples]),
        torch.tensor([targets + [IGNORE] * (length - len(targets)) for _, targets in examples]),
    )


def loss_sum(model, inputs, targets):
    logits, _ = model(inputs)
    return F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="sum")


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    total_loss = sum(loss_sum(model, inputs, targets).item() for inputs, targets in batches)
    count = sum((targets != IGNORE).sum().item() for _, targets in batches)
    loss = total_loss / count
    return {"loss": loss, "perplexity": math.exp(loss), "completion_targets": count}


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    source_checkpoint = args.pretrained_dir / "best.pt"
    original_hash = file_hash(source_checkpoint)
    tokenizer_path = args.pretrained_dir / "tokenizer.json"
    model, tokenizer = load_inference(source_checkpoint, tokenizer_path)

    documents = {split: read_documents(args.data_dir / f"{split}.jsonl") for split in ("train", "validation")}
    if any(prompt.casefold() in doc["text"].casefold()
           for split in documents.values() for doc in split for prompt in PROMPTS):
        raise ValueError("a demonstration prompt occurs verbatim in source stories")
    examples = {split: examples_from_documents(docs) for split, docs in documents.items()}
    candidates = {split: len(items) for split, items in examples.items()}
    examples = {
        split: filter_examples(tokenizer, items, model.config.context_length)
        for split, items in examples.items()
    }
    pad = tokenizer.token_to_id(PAD)
    encoded = {
        split: [encode_example(tokenizer, example, model.config.context_length) for example in items]
        for split, items in examples.items()
    }
    if not all(encoded.values()):
        raise ValueError("both splits need at least one eligible example")
    validation = encoded["validation"]
    val_batches = [collate(validation[start : start + 4], pad) for start in range(0, len(validation), 4)]

    args.output_dir.mkdir(parents=True)
    shutil.copyfile(tokenizer_path, args.output_dir / "tokenizer.json")
    for split, items in examples.items():
        with (args.output_dir / f"{split}_examples.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    started = perf_counter()
    pretrained = evaluate(model, val_batches)
    optimizer = AdamW(model.parameters(), lr=5e-5)
    best = None
    step = 0
    train_examples = encoded["train"]
    best_path = args.output_dir / "best.pt"
    settings = {
        "model_config": asdict(model.config),
        "data_hashes": {"tokenizer.json": file_hash(tokenizer_path)},
        "pretrained_sha256": original_hash,
        "seed": SEED, "learning_rate": 5e-5, "microbatch": 4,
    }
    history_path = args.output_dir / "metrics.jsonl"
    with history_path.open("w", encoding="utf-8") as history:
        while step < args.steps:
            model.train()
            total_loss = count = 0
            for _ in range(min(200, args.steps - step)):
                # Reserve time for the final validation and checkpoint write.
                if perf_counter() - started >= args.seconds - 10:
                    break
                indices = torch.randint(len(train_examples), (4,), generator=rng).tolist()
                inputs, targets = collate([train_examples[index] for index in indices], pad)
                n_targets = (targets != IGNORE).sum().item()
                optimizer.zero_grad(set_to_none=True)
                summed = loss_sum(model, inputs, targets)
                mean = summed / n_targets
                if not math.isfinite(mean.item()):
                    raise RuntimeError("non-finite fine-tuning loss")
                mean.backward()
                optimizer.step()
                step += 1
                total_loss += summed.item()
                count += n_targets
            if not count:
                break
            val = evaluate(model, val_batches)
            row = {"step": step, "train_loss": total_loss / count, **val, "elapsed_seconds": perf_counter() - started}
            if best is None or val["loss"] < best["loss"]:
                best = row
                save_checkpoint(best_path, {
                    "step": step, "run_settings": settings, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "sampler_state": rng.get_state(),
                })
            print(json.dumps(row), flush=True)
            history.write(json.dumps(row) + "\n")
            history.flush()
    elapsed = perf_counter() - started
    if best is None:
        raise RuntimeError("training budget expired before the first update")
    tuned_model, _ = load_inference(best_path, args.output_dir / "tokenizer.json")
    pretrained_model, _ = load_inference(source_checkpoint, tokenizer_path)
    generations = []
    for excerpt in PROMPTS:
        prefix = prompt_ids(tokenizer, continuation_instruction(excerpt))
        result = {"prompt": excerpt}
        for name, candidate in (("pretrained", pretrained_model), ("fine_tuned", tuned_model)):
            result[name] = tokenizer.decode(generate(
                candidate, prefix, max_new_tokens=48, eos_id=tokenizer.token_to_id(EOS),
                temperature=0.85, top_p=0.9, seed=SEED,
            ))
        generations.append(result)

    if file_hash(source_checkpoint) != original_hash:
        raise RuntimeError("source checkpoint changed")
    result = {
        "config": settings, "examples": {split: len(items) for split, items in examples.items()},
        "discarded_long_prompts": {split: candidates[split] - len(items) for split, items in examples.items()},
        "pretrained_validation": pretrained, "best_fine_tuned_validation": best,
        "steps": step, "elapsed_seconds": elapsed, "generations": generations,
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("pretrained_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    if not 11 <= args.seconds <= 300 or args.steps < 1:
        parser.error("the time budget must be 11–300 seconds and steps must be positive")
    run(args)


if __name__ == "__main__":
    main()
