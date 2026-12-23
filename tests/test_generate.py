import hashlib
from dataclasses import asdict
from unittest.mock import patch

import pytest
import torch

from tiny_gpt.generate import generate, load_inference
from tiny_gpt.model import GPT, GPTConfig
from tiny_gpt.tokenizer import BOS, EOS, train_tokenizer


@pytest.fixture
def checkpoint(tmp_path):
    tokenizer = train_tokenizer(["a small lamp", "a small book"])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    config = GPTConfig(
        vocab_size=tokenizer.get_vocab_size(), context_length=4, num_layers=1, num_heads=2, width=8
    )
    model = GPT(config)
    path = tmp_path / "demo.pt"
    torch.save(
        {
            "run_settings": {
                "model_config": asdict(config),
                "data_hashes": {"tokenizer.json": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()},
            },
            "model": model.state_dict(),
        },
        path,
    )
    return path, tokenizer_path, model


def test_loads_saved_weights_and_matching_tokenizer(checkpoint):
    path, tokenizer_path, original = checkpoint
    model, tokenizer = load_inference(path, tokenizer_path)
    assert not model.training
    assert model.config == original.config
    assert model.lm_head.weight is model.token_embedding.weight
    torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
    assert tokenizer.decode(tokenizer.encode("a small lamp").ids) == "a small lamp"


def test_rejects_a_different_tokenizer(checkpoint):
    path, tokenizer_path, _ = checkpoint
    tokenizer_path.write_bytes(tokenizer_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="tokenizer does not match"):
        load_inference(path, tokenizer_path)


def test_stops_at_eos(checkpoint):
    path, tokenizer_path, _ = checkpoint
    model, tokenizer = load_inference(path, tokenizer_path)
    eos = tokenizer.token_to_id(EOS)
    logits = torch.zeros((1, 1, model.config.vocab_size))
    logits[0, 0, eos] = 1
    with patch.object(model, "forward", return_value=(logits, None)) as forward:
        assert generate(model, [tokenizer.token_to_id(BOS)], max_new_tokens=5, eos_id=eos) == []
    assert forward.call_count == 1


def test_greedy_generation_is_deterministic(checkpoint):
    path, tokenizer_path, _ = checkpoint
    model, tokenizer = load_inference(path, tokenizer_path)
    prompt = [tokenizer.token_to_id(BOS)]
    options = {"max_new_tokens": 5, "eos_id": tokenizer.token_to_id(EOS)}
    first = generate(model, prompt, **options)
    torch.manual_seed(987)
    assert generate(model, prompt, **options) == first


def test_generation_slides_past_context_limit(checkpoint):
    _, _, model = checkpoint
    logits = torch.zeros((1, 1, model.config.vocab_size))
    logits[0, 0, 7] = 1
    prompt = [1, 8, 9, 10, 11, 12]
    with patch.object(model, "forward", return_value=(logits, None)) as forward:
        assert generate(model, prompt, max_new_tokens=6, eos_id=2) == [7] * 6
    windows = [call.args[0].tolist()[0] for call in forward.call_args_list]
    assert windows == [[9, 10, 11, 12], [10, 11, 12, 7], [11, 12, 7, 7],
                       [12, 7, 7, 7], [7, 7, 7, 7], [7, 7, 7, 7]]


@pytest.mark.parametrize("filters", [{"top_k": 1}, {"top_p": 0.6}, {"top_k": 2, "top_p": 0.6}])
def test_sampling_filters_keep_threshold_token(checkpoint, filters):
    _, _, model = checkpoint
    logits = torch.full((1, 1, model.config.vocab_size), -100.0)
    logits[0, 0, 7:9] = torch.tensor([2.0, 1.0])
    with patch.object(model, "forward", return_value=(logits, None)):
        assert generate(model, [1], max_new_tokens=5, eos_id=2, seed=42, **filters) == [7] * 5
