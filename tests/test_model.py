import pytest
import torch
from torch.nn import functional as F

from tiny_gpt.model import GPT, GPTConfig


@pytest.fixture
def model():
    return GPT(GPTConfig(vocab_size=369, context_length=8, num_layers=2, num_heads=2, width=16))


def test_logits_shape_and_next_token_loss(model):
    input_ids = torch.tensor([[1, 17, 368, 2], [1, 31, 97, 2]])
    logits, loss = model(input_ids, compute_loss=True)
    assert logits.shape == (2, 4, 369)
    assert loss.ndim == 0
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 369), input_ids[:, 1:].flatten())
    torch.testing.assert_close(loss, expected)

    one_token_logits, no_loss = model(input_ids[:, :1])
    assert one_token_logits.shape == (2, 1, 369)
    assert no_loss is None


def test_future_tokens_do_not_change_prefix_logits(model):
    model.eval()
    input_ids = torch.tensor([[1, 4, 7, 12, 13, 2], [1, 4, 7, 21, 22, 2]])
    with torch.inference_mode():
        logits, _ = model(input_ids)
        prefix_logits, _ = model(input_ids[:1, :3])

    torch.testing.assert_close(logits[0, :3], logits[1, :3])
    torch.testing.assert_close(logits[0, :3], prefix_logits[0])
    assert not torch.allclose(logits[0, 3:], logits[1, 3:])


def test_token_embeddings_and_output_weights_are_tied(model):
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.lm_head.weight.shape == (369, model.config.width)


def test_next_token_loss_has_finite_gradients(model):
    input_ids = torch.tensor([[1, 4, 7, 12, 5, 6, 20, 2], [1, 8, 9, 24, 51, 12, 19, 2]])
    _, loss = model(input_ids, compute_loss=True)
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert torch.count_nonzero(model.token_embedding.weight.grad) > 0


def test_sequence_length_is_checked(model):
    with pytest.raises(ValueError, match="sequence length"):
        model(torch.zeros((1, 9), dtype=torch.long))
    with pytest.raises(ValueError, match="at least two tokens"):
        model(torch.ones((1, 1), dtype=torch.long), compute_loss=True)
