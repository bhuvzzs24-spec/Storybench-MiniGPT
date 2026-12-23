# Short fiction corpus

## Source rights checked before acquisition

Standard Ebooks selects works in the U.S. public domain and dedicates its own editorial and production work to the public domain via CC0 1.0. The entries below are English-language short-fiction collections. The U.S. public-domain determination applies to the underlying works. Rights can vary by country.

- [Standard Ebooks public-domain policy](https://standardebooks.org/about/standard-ebooks-and-the-public-domain)
- [Standard Ebooks collections policy](https://standardebooks.org/contribute/collections-policy)
- [Standard Ebooks CC0 notice](https://standardebooks.org/ebooks/o-henry/downloads)
- [Short Fiction by O. Henry](https://standardebooks.org/ebooks/o-henry/short-fiction) · [pinned source](https://github.com/standardebooks/o-henry_short-fiction/tree/b95b7a591df2799b11d8d4c60891486ad499ef1d)
- [Short Fiction by Edgar Allan Poe](https://standardebooks.org/ebooks/edgar-allan-poe/short-fiction) · [pinned source](https://github.com/standardebooks/edgar-allan-poe_short-fiction/tree/e6c92d42e9835729b12ab9ad5a822abb38c91f02)

The archive license files also confirm the U.S. public-domain status of the source text and CC0 dedication of production contributions.

## Distribution permissions

The underlying stories can be copied, adapted, and redistributed in the United States as public-domain text. Standard Ebooks applies CC0 to its own contributions, which permits copying, modification, and redistribution to the extent covered by that dedication. Outside the United States, verify the underlying works' public-domain status in the relevant jurisdiction. Keep the author names, edition links, and archive provenance with any redistributed copy. The prepared splits and source archives are excluded from Git. [CC0 1.0 deed](https://creativecommons.org/publicdomain/zero/1.0/)

## Preparation

The corpus contains one story per JSONL record. The extractor keeps story titles and prose, normalizes Unicode and whitespace, and removes markup, front matter, end matter, and footnote reference markers. It deduplicates normalized story bodies before shuffling, including reprints with different titles or punctuation. The existing splitter assigns whole stories using seed 42 and an approximately 80/10/10 split. The byte-level BPE tokenizer is fit only on training stories.

The prepared files are in `data/short-fiction/`. See `metrics.json` for archive hashes and measured counts. Text byte counts use UTF-8, and token counts include one BOS and one EOS per story.

To reproduce from the project directory, download the ZIP archives at the two pinned revisions above and name them `edgar-allan-poe.zip` and `o-henry.zip`. Pass them to the extractor with a new destination directory.

```sh
python3 -m tiny_gpt.prepare_fiction data/short-fiction-rebuild \
  /path/to/edgar-allan-poe.zip /path/to/o-henry.zip
```
