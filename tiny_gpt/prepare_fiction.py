import argparse
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from .prepare import Document, prepare, read_documents
from .tokenizer import load_tokenizer

XHTML = "{http://www.w3.org/1999/xhtml}"
EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
TEXT_BLOCKS = {"p", "li", "dt", "dd", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "cite", "address"}
OMITTED_TAGS = {"aside", "figure", "img", "script", "style"}
INVISIBLE_FORMATTING = dict.fromkeys(map(ord, "\u00ad\u200b\u2060\ufeff"))


def clean_block(text: str) -> str:
    text = unicodedata.normalize("NFC", text.translate(INVISIBLE_FORMATTING))
    return "\n".join(" ".join(line.split()) for line in text.split("\n") if line.strip())


def inline_text(element: ET.Element) -> str:
    tag = element.tag.removeprefix(XHTML)
    if tag in OMITTED_TAGS or "noteref" in element.get(EPUB_TYPE, "").split():
        return ""
    if tag == "br":
        return "\n"
    if tag == "tr":
        return " ".join(inline_text(cell) for cell in element)
    parts = [(element.text or "").replace("\n", " ")]
    for child in element:
        parts.extend((inline_text(child), (child.tail or "").replace("\n", " ")))
    return "".join(parts)


def story_blocks(element: ET.Element, title: ET.Element) -> Iterator[str]:
    tag = element.tag.removeprefix(XHTML)
    if element is title or tag in OMITTED_TAGS:
        return
    if tag == "hr":
        yield "* * *"
    elif tag in TEXT_BLOCKS:
        if text := clean_block(inline_text(element)):
            yield text
    else:
        for child in element:
            yield from story_blocks(child, title)


def stories(archive: Path) -> Iterator[tuple[Document, str]]:
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if "/src/epub/text/" not in name or not name.endswith(".xhtml"):
                continue
            root = ET.fromstring(source.read(name))
            for article in root.findall(f"./{XHTML}body/{XHTML}article"):
                if "se:short-story" not in article.get(EPUB_TYPE, "").split():
                    continue
                title_node = article.find(f".//{XHTML}h2")
                if title_node is None:
                    raise ValueError(f"{name}: story title missing")
                title = clean_block(inline_text(title_node))
                body = "\n\n".join(story_blocks(article, title_node))
                if not title or not body:
                    raise ValueError(f"{name}: story title or body is empty")
                document_id = f"{archive.stem}:{article.attrib['id']}"
                # Compare bodies independently of title, punctuation and formatting.
                key = " ".join(re.findall(r"[^\W_]+", body.casefold()))
                yield {"id": document_id, "text": f"{title}\n\n{body}"}, key


def prepare_fiction(archives: list[Path], destination: Path, seed: int = 42) -> dict:
    if destination.exists():
        raise FileExistsError(f"output directory already exists: {destination}")
    documents = []
    seen = set()
    sources = {}
    for archive in sorted(archives, key=lambda path: path.name):
        if archive.name in sources:
            raise ValueError(f"duplicate archive name: {archive.name}")
        counts = {"candidates": 0, "retained": 0}
        for document, key in stories(archive):
            counts["candidates"] += 1
            if key not in seen:
                seen.add(key)
                documents.append(document)
                counts["retained"] += 1
        if not counts["candidates"]:
            raise ValueError(f"{archive}: no marked short stories found")
        with archive.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        sources[archive.name] = {**counts, "archive_bytes": archive.stat().st_size, "sha256": digest}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        corpus, prepared = Path(temporary) / "stories.jsonl", Path(temporary) / "prepared"
        with corpus.open("w", encoding="utf-8") as output:
            for document in documents:
                output.write(json.dumps(document, ensure_ascii=False) + "\n")
        prepare(corpus, prepared, seed=seed, vocab_size=4096)

        tokenizer = load_tokenizer(prepared / "tokenizer.json")
        splits = {}
        for split in ("train", "validation", "test"):
            texts = [document["text"] for document in read_documents(prepared / f"{split}.jsonl")]
            splits[split] = {
                "documents": len(texts),
                "text_bytes": sum(len(text.encode("utf-8")) for text in texts),
                "tokens_including_bos_eos": sum(len(tokenizer.encode(text).ids) for text in texts),
            }
        metrics = {
            "seed": seed,
            "vocabulary_size": tokenizer.get_vocab_size(),
            "sources": sources,
            "splits": splits,
        }
        (prepared / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        prepared.rename(destination)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare short-fiction text from Standard Ebooks source ZIPs.")
    parser.add_argument("destination", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        metrics = prepare_fiction(args.archives, args.destination, args.seed)
        print(json.dumps(metrics, indent=2))
    except (BadZipFile, ET.ParseError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
