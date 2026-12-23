from zipfile import ZipFile

from tiny_gpt.prepare import read_documents
from tiny_gpt.prepare_fiction import prepare_fiction
from tiny_gpt.tokenizer import load_tokenizer


def test_prepares_clean_unique_whole_stories(tmp_path):
    archive = tmp_path / "author.zip"
    with ZipFile(archive, "w") as source:
        entries = [
            ("first", "First story", '<p>A <em>small</em> lamp<a epub:type="noteref">17</a>.</p><p>Café.</p>'),
            ("reprint", "Another title", "<p>A small lamp!</p><p>Cafe\u0301.</p>"),
            ("second", "Second story", "<p>At the ocean.</p>"),
            ("third", "Third story", "<p>Over the hill.</p>"),
        ]
        for name, title, body in entries:
            source.writestr(
                f"source/src/epub/text/{name}.xhtml",
                f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                f'<body><article id="{name}" epub:type="se:short-story"><h2>{title}</h2>'
                f"{body}</article></body></html>",
            )
        source.writestr(
            "source/src/epub/text/colophon.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Editorial material.</p></body></html>',
        )

    output = tmp_path / "prepared"
    metrics = prepare_fiction([archive], output)
    counts = metrics["sources"][archive.name]
    assert (counts["candidates"], counts["retained"]) == (4, 3)
    docs = [
        document
        for split in ("train", "validation", "test")
        for document in read_documents(output / f"{split}.jsonl")
    ]
    assert {document["id"] for document in docs} == {"author:first", "author:second", "author:third"}
    assert next(doc["text"] for doc in docs if doc["id"] == "author:first") == "First story\n\nA small lamp.\n\nCafé."
    tokenizer = load_tokenizer(output / "tokenizer.json")
    assert sum(split["tokens_including_bos_eos"] for split in metrics["splits"].values()) == sum(
        len(tokenizer.encode(document["text"]).ids) for document in docs
    )
