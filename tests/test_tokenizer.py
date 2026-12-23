import pytest

from tiny_gpt.tokenizer import BOS, EOS, PAD, load_tokenizer, train_tokenizer


@pytest.fixture
def tokenizer():
    return train_tokenizer(["train train train", "a small train made of letters"], vocab_size=320)


def test_encoding_learns_merges(tokenizer):
    encoding = tokenizer.encode("train", add_special_tokens=False)
    assert encoding.tokens == ["train"]
    assert encoding.ids == [tokenizer.token_to_id("train")]


@pytest.mark.parametrize("text", ["", "  leading spaces\tand a newline\r\n", "Train!  "])
def test_decoding_preserves_text(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text).ids) == text


def test_unseen_unicode_round_trips(tokenizer):
    text = "café, cafe\u0301, 日本語, مرحبًا, 👩🏽‍💻"
    assert tokenizer.decode(tokenizer.encode(text).ids) == text


def test_special_tokens(tokenizer):
    assert [tokenizer.token_to_id(token) for token in (PAD, BOS, EOS)] == [0, 1, 2]
    raw = tokenizer.encode("train", add_special_tokens=False).ids
    encoded = tokenizer.encode("train")
    assert encoded.ids == [1, *raw, 2]
    assert encoded.special_tokens_mask == [1, 0, 1]
    assert tokenizer.decode([0, *encoded.ids]) == "train"
    assert tokenizer.decode([0, *encoded.ids], skip_special_tokens=False) == f"{PAD}{BOS}train{EOS}"


def test_reloaded_tokenizer_preserves_literal_special_tokens(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    reloaded = load_tokenizer(path)
    text = f"Read {PAD}, {BOS} and {EOS} literally."
    encoded = reloaded.encode(text)
    assert encoded.ids == tokenizer.encode(text).ids
    assert not {0, 1, 2}.intersection(encoded.ids[1:-1])
    assert reloaded.decode(encoded.ids) == text
