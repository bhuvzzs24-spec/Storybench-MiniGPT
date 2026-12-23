import pytest
import torch
from torch.nn import functional as F

from tiny_gpt.finetune import IGNORE, Example, collate, encode_example, examples_from_documents, loss_sum, prompt_ids
from tiny_gpt.model import GPT, GPTConfig
from tiny_gpt.tokenizer import EOS, train_tokenizer


@pytest.fixture
def tokenizer():
    return train_tokenizer(["User: Continue the story. Assistant: The cat went home."])


def test_prompt_and_padding_are_masked_and_first_response_token_is_scored(tokenizer):
    example = Example("story", "Continue the story.", "The cat went home.", True)
    prefix = prompt_ids(tokenizer, example.user)
    completion = tokenizer.encode(example.assistant, add_special_tokens=False).ids
    completion.append(tokenizer.token_to_id(EOS))
    inputs, targets = encode_example(tokenizer, example, 128)
    assert inputs == (prefix + completion)[:-1]
    assert targets == [IGNORE] * (len(prefix) - 1) + completion
    batch, labels = collate([(inputs, targets), ([1, 9], [IGNORE, 8])], pad_id=0)
    assert labels[1, 2:].eq(IGNORE).all()
    assert batch[1, 2:].eq(0).all()

    model = GPT(GPTConfig(vocab_size=tokenizer.get_vocab_size(), num_layers=1, num_heads=2, width=8))
    logits, _ = model(batch)
    active = labels != IGNORE
    torch.testing.assert_close(loss_sum(model, batch, labels), F.cross_entropy(logits[active], labels[active], reduction="sum"))


def test_story_examples_are_deterministic_and_never_join_documents():
    documents = [{"id": name, "text": " ".join([name] * 70)} for name in ("alpha", "beta")]
    examples = examples_from_documents(documents)
    assert examples == examples_from_documents(documents)
    assert len(examples) == 24
    for example in examples:
        assert set(example.assistant.split()) == {example.story_id}
        assert set(example.user.split("\n\n")[1].split()) == {example.story_id}
    assert sum(example.ends_story for example in examples) == 2
