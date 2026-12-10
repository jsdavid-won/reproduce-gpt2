from dataclasses import dataclass

from torch import nn


@dataclass
class GPTConfig:
    context_length: int = 256
    vocab_size: int = 65
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.d_model),
                "wpe": nn.Embedding(config.context_length, config.d_model),
                "h": nn.ModuleList([Block(config) for _ in range(config.n_layers)]),
                "ln_f": nn.LayerNorm(config.d_model),
            }
        )

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
