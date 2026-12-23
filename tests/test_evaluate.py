import math

import pytest
import torch

from tiny_gpt.evaluate import IGNORE, evaluation_batches, score_batch, unigram_logits


def test_windows_score_each_target_once_without_crossing_documents():
    batches = list(evaluation_batches([[1, 4, 5, 6, 2], [1, 7, 2]], 3, 2, 0))
    assert batches[0][0].tolist() == [[1, 4, 5], [6, 0, 0]]
    assert batches[0][1].tolist() == [[4, 5, 6], [2, IGNORE, IGNORE]]
    assert batches[1][0].tolist() == [[1, 7]]
    assert batches[1][1].tolist() == [[7, 2]]


def test_scoring_masks_padding_and_counts_top_k():
    logits = torch.tensor([[[6., 5., 4., 3., 2., 1.]] * 4])
    targets = torch.tensor([[0, 4, 5, IGNORE]])
    loss, top1, top5, tokens = score_batch(logits, targets)
    expected = 3 * math.log(sum(math.exp(x) for x in range(1, 7))) - (6 + 2 + 1)
    assert loss == pytest.approx(expected)
    assert (top1, top5, tokens) == (1, 2, 3)


def test_unigram_counts_targets_and_smooths_unseen_tokens():
    logits = unigram_logits([[1, 3, 3, 2], [1, 4, 2]], 5)
    torch.testing.assert_close(logits.exp(), torch.tensor([1., 1., 3., 3., 2.]))
