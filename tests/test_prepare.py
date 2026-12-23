import json
from pathlib import Path

import pytest

from tiny_gpt.prepare import prepare, read_documents, split_documents
from tiny_gpt.tokenizer import load_tokenizer


def write_corpus(path, documents):
    path.write_text("".join(json.dumps(document) + "\n" for document in documents), encoding="utf-8")


def test_splits_are_reproducible_and_deduplicated(tmp_path):
    sample = Path(__file__).resolve().parents[1] / "data" / "sample.jsonl"
    documents = read_documents(sample)
    corpus = tmp_path / "corpus.jsonl"
    duplicate = {"id": "99", "text": documents[0]["text"]}
    write_corpus(corpus, [duplicate, *reversed(documents)])
    expected = split_documents(documents, seed=42)
    actual = split_documents(read_documents(corpus), seed=42)
    assert actual == expected
    assert [len(actual[split]) for split in ("train", "validation", "test")] == [8, 1, 1]
    assigned = [document["id"] for split in actual.values() for document in split]
    assert sorted(assigned) == sorted(document["id"] for document in documents)


def test_prepare_trains_on_training_documents_only(tmp_path):
    source, destination = tmp_path / "corpus.jsonl", tmp_path / "prepared"
    documents = [{"id": str(index), "text": f"learning learning document {index}"} for index in range(10)]
    splits = split_documents(documents, seed=42)
    splits["validation"][0]["text"] = "validationmarker validationmarker"
    splits["test"][0]["text"] = "testmarker testmarker"
    write_corpus(source, documents)

    prepare(source, destination)

    for name, expected in splits.items():
        assert read_documents(destination / f"{name}.jsonl") == expected
    tokenizer = load_tokenizer(destination / "tokenizer.json")
    assert tokenizer.token_to_id("learning") is not None
    for word in ("validationmarker", "testmarker"):
        assert len(tokenizer.encode(word, add_special_tokens=False).ids) > 1
        assert tokenizer.decode(tokenizer.encode(word).ids) == word
    with pytest.raises(FileExistsError):
        prepare(source, destination)
