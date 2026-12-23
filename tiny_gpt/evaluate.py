"""Score a checkpoint and two baselines on held-out documents."""

import argparse
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .generate import generate, load_inference
from .model import GPT
from .prepare import read_documents
from .tokenizer import BOS, EOS, PAD

PROMPTS = (
    "The locksmith found a silver key inside the loaf of bread.",
    "As the last ferry pulled away, Clara waved to the empty pier.",
    "I had promised the old watchmaker that I would return before dawn.",
    "The village postmaster kept one letter in a blue tin under his desk.",
    "When the lamps went out in the boarding house, someone began to sing.",
)
SEED = 42
IGNORE = -100


def evaluation_batches(sequences, context_length, batch_size, pad_id):
    windows = [
        sequence[start : start + context_length + 1]
        for sequence in sequences
        for start in range(0, len(sequence) - 1, context_length)
    ]
    for start in range(0, len(windows), batch_size):
        group = windows[start : start + batch_size]
        length = max(len(window) - 1 for window in group)
        inputs = [window[:-1] + [pad_id] * (length + 1 - len(window)) for window in group]
        targets = [window[1:] + [IGNORE] * (length + 1 - len(window)) for window in group]
        yield torch.tensor(inputs), torch.tensor(targets)


def unigram_logits(sequences, vocab_size):
    counts = torch.ones(vocab_size, dtype=torch.long)
    for sequence in sequences:
        counts += torch.bincount(torch.tensor(sequence[1:]), minlength=vocab_size)
    return counts.float().log()


def score_batch(logits, targets):
    mask = targets != IGNORE
    loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="sum")
    best = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
    matches = (best == targets.unsqueeze(-1)) & mask.unsqueeze(-1)
    return loss.item(), matches[..., 0].sum().item(), matches.any(dim=-1).sum().item(), mask.sum().item()


@torch.inference_mode()
def evaluate_model(predict, batches, context_length):
    warm = torch.zeros((len(batches[0][0]), context_length), dtype=torch.long)
    for _ in range(3):
        score_batch(predict(warm), warm)
    sums = [0.0, 0, 0, 0]
    times = []
    for inputs, targets in batches:
        start = perf_counter()
        stats = score_batch(predict(inputs), targets)
        times.append(perf_counter() - start)
        sums = [total + count for total, count in zip(sums, stats)]
    loss, top1, top5, tokens = sums
    loss /= tokens
    seconds = sum(times)
    return {
        "tokens": tokens, "loss": loss, "perplexity": math.exp(loss),
        "top1_accuracy": top1 / tokens, "top5_accuracy": top5 / tokens,
        "scoring_seconds": seconds, "tokens_per_second": tokens / seconds,
        "median_batch_ms": 1000 * statistics.median(times),
        "p95_batch_ms": 1000 * sorted(times)[math.ceil(0.95 * len(times)) - 1],
    }


def sample_prompts(model, tokenizer):
    bos, eos = tokenizer.token_to_id(BOS), tokenizer.token_to_id(EOS)
    generate(model, [bos], max_new_tokens=4, eos_id=eos)
    samples = []
    for prompt in PROMPTS:
        ids = [bos, *tokenizer.encode(prompt, add_special_tokens=False).ids]
        start = perf_counter()
        output = generate(model, ids, max_new_tokens=48, eos_id=eos, temperature=0.85, top_p=0.9, seed=SEED)
        elapsed = perf_counter() - start
        trigrams = list(zip(output, output[1:], output[2:]))
        samples.append({
            "prompt": prompt, "continuation": tokenizer.decode(output),
            "generated_tokens": len(output), "latency_ms": elapsed * 1000,
            "tokens_per_second": len(output) / elapsed,
            "repeated_trigram_fraction": 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0,
        })
    return samples


def render_markdown(results):
    lines = [
        "# Fiction test evaluation", "", results["protocol"], "",
        "| Model | Loss | Perplexity | Top-1 | Top-5 | Targets/s | Median batch | P95 batch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, scores in results["models"].items():
        lines.append(
            f"| {name} | {scores['loss']:.4f} | {scores['perplexity']:.2f} "
            f"| {scores['top1_accuracy']:.2%} | {scores['top5_accuracy']:.2%} "
            f"| {scores['tokens_per_second']:,.0f} | {scores['median_batch_ms']:.2f} ms "
            f"| {scores['p95_batch_ms']:.2f} ms |"
        )
    generation = results["generation"]
    lines.extend([
        "", "## Fixed-prompt generation", "",
        f"Temperature 0.85, top-p 0.9, seed 42 per prompt, and up to 48 new tokens. "
        f"Aggregate generation throughput was {generation['tokens_per_second']:.1f} tokens/s. "
        f"Median full-continuation latency was {generation['median_latency_ms']:.1f} ms.", "",
    ])
    for item in generation["samples"]:
        lines.extend([
            f"**Prompt** {item['prompt']}", "",
            "~~~text", item["continuation"], "~~~", "",
            f"Repeated token trigrams made up {item['repeated_trigram_fraction']:.1%} of the continuation.", "",
        ])
        if "assessment" in item:
            lines.extend([item["assessment"], ""])
    if "assessment" in generation:
        lines.extend(["## Assessment", "", generation["assessment"], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, tokenizer = load_inference(args.run_dir / "best.pt", args.run_dir / "tokenizer.json")
    torch.manual_seed(SEED)
    random_model = GPT(model.config).eval()
    training_docs = read_documents(args.data_dir / "train.jsonl")
    if any(prompt.casefold() in doc["text"].casefold() for doc in training_docs for prompt in PROMPTS):
        raise ValueError("a fixed prompt occurs verbatim in training text")
    prior = unigram_logits((tokenizer.encode(doc["text"]).ids for doc in training_docs), model.config.vocab_size)
    test_docs = read_documents(args.data_dir / "test.jsonl")
    sequences = [tokenizer.encode(doc["text"]).ids for doc in test_docs]
    batches = list(evaluation_batches(sequences, model.config.context_length, 4, tokenizer.token_to_id(PAD)))
    models = {
        "Pretrained GPT": lambda inputs: model(inputs)[0],
        "Random GPT": lambda inputs: random_model(inputs)[0],
        "Training unigram": lambda inputs: prior.expand(*inputs.shape, -1),
    }
    scores = {name: evaluate_model(predict, batches, model.config.context_length) for name, predict in models.items()}
    targets = sum(len(sequence) - 1 for sequence in sequences)
    assert all(score["tokens"] == targets for score in scores.values())
    samples = sample_prompts(model, tokenizer)
    results = {
        "protocol": (
            f"CPU, 4 threads, up to 4 windows per batch. All models scored the same {targets:,} next-token "
            f"targets across {len(test_docs)} test stories. Each story starts with BOS and scores through EOS. "
            "Contexts reset after each window. Padding is ignored. Perplexity is exp(mean cross-entropy). "
            "Timings cover warm CPU forward and metric calculation over the held-out batches. "
            "The unigram uses cached add-one-smoothed training frequencies. The random GPT uses seed 42."
        ),
        "checkpoint_step": json.loads((args.run_dir / "summary.json").read_text())["best_step"],
        "model_config": vars(model.config),
        "test_documents": len(test_docs), "test_targets": targets, "models": scores,
        "generation": {
            "tokens_per_second": sum(s["generated_tokens"] for s in samples) / sum(s["latency_ms"] / 1000 for s in samples),
            "median_latency_ms": statistics.median(s["latency_ms"] for s in samples), "samples": samples,
        },
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "results.md").write_text(render_markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
