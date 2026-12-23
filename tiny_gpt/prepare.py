import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from .tokenizer import train_tokenizer


class Document(TypedDict):
    id: str
    text: str


def read_documents(path: Path) -> list[Document]:
    documents: dict[str, Document] = {}
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                document_id, text = record["id"], record["text"]
                if not isinstance(document_id, str) or not document_id.strip():
                    raise ValueError("id must be a nonempty string")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("text must be a nonempty string")
                document_id.encode("utf-8")
                text.encode("utf-8")
                if document_id in seen_ids:
                    raise ValueError(f"duplicate document ID {document_id!r}")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error

            seen_ids.add(document_id)
            existing = documents.get(text)
            if existing is None or document_id < existing["id"]:
                documents[text] = {"id": document_id, "text": text}

    return list(documents.values())


def split_documents(documents: list[Document], seed: int) -> dict[str, list[Document]]:
    if len(documents) < 3:
        raise ValueError("at least three distinct documents are required")

    shuffled = sorted(documents, key=lambda document: document["id"])
    random.Random(seed).shuffle(shuffled)
    holdout_size = max(1, len(shuffled) // 10)
    return {
        "train": shuffled[2 * holdout_size :],
        "validation": shuffled[:holdout_size],
        "test": shuffled[holdout_size : 2 * holdout_size],
    }


def prepare(source: Path, destination: Path, seed: int = 42, vocab_size: int = 4096) -> None:
    if destination.exists():
        raise FileExistsError(f"output directory already exists: {destination}")

    splits = split_documents(read_documents(source), seed)
    tokenizer = train_tokenizer((document["text"] for document in splits["train"]), vocab_size)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        for split, documents in splits.items():
            with (staging / f"{split}.jsonl").open("w", encoding="utf-8") as output:
                for document in documents:
                    output.write(json.dumps(document, ensure_ascii=False) + "\n")
        tokenizer.save(str(staging / "tokenizer.json"))
        staging.rename(destination)

    counts = ", ".join(f"{split}={len(documents)}" for split, documents in splits.items())
    print(f"Documents: {counts}. Vocabulary: {tokenizer.get_vocab_size()} tokens.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a local corpus and train a byte-level BPE tokenizer.")
    parser.add_argument("source", type=Path, help="UTF-8 JSONL corpus with id and text fields")
    parser.add_argument("destination", type=Path, help="new directory for splits and tokenizer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    try:
        prepare(args.source, args.destination, args.seed, args.vocab_size)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
