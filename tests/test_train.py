from pathlib import Path

import torch

from tiny_gpt.prepare import prepare
from tiny_gpt.train import TrainConfig, train


def test_resumed_training_matches_uninterrupted_training(tmp_path):
    data = tmp_path / "prepared"
    corpus = Path(__file__).resolve().parents[1] / "data" / "sample.jsonl"
    prepare(corpus, data)
    (data / "test.jsonl").unlink()
    config = TrainConfig(context_length=8, batch_size=1)
    continuous = tmp_path / "continuous.pt"
    resumed = tmp_path / "resumed.pt"

    train(data, continuous, config, steps=3, device_name="cpu")
    train(data, resumed, config, steps=1, device_name="cpu")
    train(data, resumed, config, steps=3, device_name="cpu", resume=True)

    expected = torch.load(continuous, map_location="cpu", weights_only=True)
    actual = torch.load(resumed, map_location="cpu", weights_only=True)
    assert actual["step"] == expected["step"] == 3
    assert actual["optimizer"]["state"]
    torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
    torch.testing.assert_close(actual["optimizer"], expected["optimizer"], rtol=0, atol=0)
    torch.testing.assert_close(actual["sampler_state"], expected["sampler_state"], rtol=0, atol=0)
