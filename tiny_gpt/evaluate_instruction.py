"""Score frozen checkpoints on identical held-out assistant completions."""

import argparse
import json
from pathlib import Path

import torch

from .finetune import collate, encode_example, evaluate, examples_from_documents, file_hash, filter_examples
from .generate import load_inference
from .prepare import read_documents
from .tokenizer import PAD


def compare(test_path: Path, pretrained_dir: Path, fine_tuned_dir: Path) -> dict:
    torch.set_num_threads(4)
    models = {}
    hashes = {}
    tokenizer_hash = None
    for name, directory in (("pretrained", pretrained_dir), ("fine_tuned", fine_tuned_dir)):
        checkpoint, tokenizer_path = directory / "best.pt", directory / "tokenizer.json"
        hashes[name] = file_hash(checkpoint)
        actual_hash = file_hash(tokenizer_path)
        if tokenizer_hash is not None and actual_hash != tokenizer_hash:
            raise ValueError("the checkpoints must use the same tokenizer")
        tokenizer_hash = actual_hash
        models[name], tokenizer = load_inference(checkpoint, tokenizer_path)
    if models["pretrained"].config != models["fine_tuned"].config:
        raise ValueError("the checkpoints must use the same architecture")

    documents = read_documents(test_path)
    context_length = models["pretrained"].config.context_length
    candidates = examples_from_documents(documents)
    examples = filter_examples(tokenizer, candidates, context_length)
    if not examples:
        raise ValueError("no eligible instruction examples in the held-out file")
    encoded = [encode_example(tokenizer, example, context_length) for example in examples]
    batches = [collate(encoded[index : index + 4], tokenizer.token_to_id(PAD)) for index in range(0, len(encoded), 4)]
    scores = {name: evaluate(model, batches) for name, model in models.items()}
    return {
        "protocol": "Frozen CPU inference on identical held-out story continuations. "
        "Mean next-token cross-entropy is weighted by assistant targets only. Prompt and padding are masked. "
        "Perplexity is the exponential of that loss.",
        "test_sha256": file_hash(test_path),
        "checkpoint_sha256": hashes,
        "tokenizer_sha256": tokenizer_hash,
        "test_stories": len(documents),
        "examples": len(examples),
        "discarded_long_prompts": len(candidates) - len(examples),
        "models": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_jsonl", type=Path)
    parser.add_argument("pretrained_dir", type=Path)
    parser.add_argument("fine_tuned_dir", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    results = compare(args.test_jsonl, args.pretrained_dir, args.fine_tuned_dir)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
