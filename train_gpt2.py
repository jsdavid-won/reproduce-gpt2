import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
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


# I personally don't like how some of the attributes are named, but still followed them
# for ease when comparing against Karpathy's implementation and loading weights from HF


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0

        # Matrix for getting Q, K, V all at once
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model)
        # Output matrix
        self.c_proj = nn.Linear(config.d_model, config.d_model)

        self.n_heads = config.n_heads

        # For masking
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.context_length, config.context_length)),
        )

    def forward(self, x):
        B, T, C = x.size()  # batch size, seq length, number of channels / emb dim

        qkv = self.c_attn(x)  # (B, T, 3C)
        q, k, v = qkv.split(C, dim=2)  # Each have shape (B, T, C)

        # Reshape all to (B, n_heads, T, C // n_heads). Call hs = C // n_heads.
        # Transposing is necessary to do one matmul for all heads at once since matmul
        # operates on the last two dims.
        q = q.reshape(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

        # Scaled dot product attention
        attn = (q @ k.transpose(-1, -2)) / math.sqrt(k.size(-1))  # (B, n_heads, T, T)
        attn = attn.masked_fill(self.bias[:T, :T] == 0, -float("inf"))
        attn = F.softmax(attn, dim=-1)
        y = attn @ v  # (B, n_heads, T, hs)
        # Concatenate outputs of all self-attention heads
        y = y.transpose(1, 2).reshape(B, T, C)  # (B, T, C)

        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.d_model, 4 * config.d_model)
        self.gelu = nn.GELU(approximate="tanh")  # tanh approximation to match GPT-2
        self.c_proj = nn.Linear(4 * config.d_model, config.d_model)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))
