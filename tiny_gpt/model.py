from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int = 128
    num_layers: int = 4
    num_heads: int = 4
    width: int = 192

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.context_length, self.num_layers, self.num_heads, self.width) < 1:
            raise ValueError("all model dimensions must be positive")
        if self.width % self.num_heads:
            raise ValueError("width must be divisible by num_heads")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_width = config.width // config.num_heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.projection = nn.Linear(config.width, config.width)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, sequence_length, width = x.shape
        qkv = self.qkv(x).reshape(batch_size, sequence_length, 3, self.num_heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch_size, sequence_length, width)
        return self.projection(attended)


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.width, 4 * config.width),
            nn.GELU(),
            nn.Linear(4 * config.width, config.width),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context_length, config.width)
        self.blocks = nn.Sequential(*(TransformerBlock(config) for _ in range(config.num_layers)))
        self.final_norm = nn.LayerNorm(config.width)
        self.lm_head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, input_ids: Tensor, *, compute_loss: bool = False) -> tuple[Tensor, Tensor | None]:
        """Return per-position logits and, optionally, mean next-token cross-entropy."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        sequence_length = input_ids.size(1)
        if not 1 <= sequence_length <= self.config.context_length:
            raise ValueError(f"sequence length must be between 1 and {self.config.context_length}")
        if compute_loss and sequence_length < 2:
            raise ValueError("next-token loss requires at least two tokens")

        positions = torch.arange(sequence_length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        logits = self.lm_head(self.final_norm(self.blocks(x)))

        loss = None
        if compute_loss:
            # Each position predicts the following token within its own sequence.
            loss = F.cross_entropy(logits[:, :-1, :].transpose(1, 2), input_ids[:, 1:].long())
        return logits, loss
