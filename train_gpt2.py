import inspect
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import tiktoken
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

total_batch_size = 524288  # Closest "nice" number to 0.5 M
B, T = 16, 1024

max_lr = 6e-4
min_factor = 0.1  # min_lr = max_lr * min_factor
warmup_steps = 10
max_steps = 100


def main():
    # --- Setup ------------------------------------------------------------------------

    ddp = "RANK" in os.environ
    if ddp:
        assert torch.cuda.is_available()
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        init_process_group(backend="nccl")
        master_process = ddp_rank == 0
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    device_type = "cuda" if device.startswith("cuda") else device
    if master_process:
        print(f"Device (type): {device_type}")

    torch.manual_seed(1337)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1337)
    elif torch.backends.mps.is_available():
        torch.mps.manual_seed(1337)

    torch.set_float32_matmul_precision("high")  # Basically doesn't do anything on MPS

    assert total_batch_size % (B * T * ddp_world_size) == 0, (
        "total_batch_size must be divisible by B * T * ddp_world_size"
    )
    grad_accum_steps = total_batch_size // (B * T * ddp_world_size)
    if master_process:
        print(f"Desired batch size: {total_batch_size}")
        print(f"Number of gradient accumulation steps: {grad_accum_steps}")

    # --- Initialization ---------------------------------------------------------------

    train_loader = DataLoaderLite(
        B=B,
        T=T,
        process_rank=ddp_rank,
        num_processes=ddp_world_size,
        verbose=master_process,
    )

    model = GPT(GPTConfig(vocab_size=50304))
    model.to(device)
    raw_model = model
    model = torch.compile(model)  # Also basically doesn't do anything on MPS
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    optimizer = raw_model.configure_optimizer(
        lr=max_lr, weight_decay=0.01, device=device, verbose=master_process
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr_factor)

    # --- Training ---------------------------------------------------------------------

    def micro_step(sync_grads: bool):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        sync_ctx = model.no_sync() if (ddp and not sync_grads) else nullcontext()
        with sync_ctx:
            with torch.autocast(
                device_type=device_type, dtype=torch.bfloat16, enabled=(device != "mps")
            ):
                _, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss.backward()
        return loss.detach()

    for step in range(max_steps):
        t0 = time.perf_counter()

        # Forward/backward passes with gradient accumulation
        optimizer.zero_grad()
        loss_accum = 0.0
        for i in range(grad_accum_steps):
            loss_accum += micro_step(sync_grads=(i == grad_accum_steps - 1))
        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

        # Gradient clipping and optimizer and scheduler steps
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()

        # Timing
        if device_type == "cuda":
            torch.cuda.synchronize()
        elif device_type == "mps":
            torch.mps.synchronize()
        dt_s = time.perf_counter() - t0
        dt_ms = dt_s * 1000
        tok_per_sec = (B * T * grad_accum_steps * ddp_world_size) / dt_s

        # Logs
        if master_process:
            print(
                f"step: {step} | "
                f"loss: {loss_accum.item():.6f} | "
                f"lr: {lr:.4e} | "
                f"norm: {norm:.4f} | "
                f"dt: {dt_ms:.2f} ms | "
                f"token throughput: {tok_per_sec:.2f} tok/sec"
            )

    # --- Cleanup ----------------------------------------------------------------------

    if ddp:
        destroy_process_group()

    # NUM_RETURN_SEQUENCES = 5
    # MAX_LENGTH = 30
    # torch.manual_seed(42)
    # # torch.cuda.manual_seed(42)
    # torch.mps.manual_seed(42)
    # print("Generating responses")
    # while x.size(1) < MAX_LENGTH:
    #     with torch.no_grad():
    #         # Get logits for next token
    #         logits = model(x)  # (B, T, vocab_size)
    #         logits = logits[:, -1, :]  # (B, vocab_size)
    #         # Top-k sampling
    #         topk_logits, topk_indices = torch.topk(logits, 50)  # (B, 50)
    #         probs = F.softmax(topk_logits, dim=-1)  # (B, 50)
    #         # idxs contains the indices sampled from probs
    #         idxs = torch.multinomial(probs, 1)  # (B, 1)
    #         # Use idxs to index into the actual token indices
    #         preds = torch.gather(topk_indices, -1, idxs)  # (B, 1)
    #         # Add the predicted tokens to the input
    #         x = torch.cat((x, preds), dim=1)

    # for i in range(NUM_RETURN_SEQUENCES):
    #     tokens = x[i, :MAX_LENGTH].tolist()
    #     txt = enc.decode(tokens)
    #     print(f"> {txt}")


def get_lr_factor(step):
    # Linear LR warmup
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    # Cosine decay
    elif step < max_steps:
        decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
        coeff = 0.5 * (1 + math.cos(decay_ratio * math.pi))
        return min_factor + coeff * (1 - min_factor)
    else:
        return min_factor


@dataclass
class GPTConfig:
    context_length: int = 1024
    vocab_size: int = 50257
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768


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
        # Note that without custom initialization, assigning the other way around is
        # better, even though the version below makes more sense conceptually (we're
        # reusing the token embeddings weights for the final linear layer, not the other
        # way around). The reason for this is that by default, N(0, 1) is used to
        # initialize the embedding matrix, which leads to a sharper output distribution
        # (variance increases at the output layer) and thus more overconfidently wrong
        # predictions upon initialization.
        self.lm_head.weight = self.transformer.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idxs, targets=None):
        B, T = idxs.size()  # noqa: RUF059
        assert T <= self.config.context_length, (
            f"Sequence length ({T}) exceeds max context length ({self.config.context_length})"
        )

        # Token embeddings
        tok_embds = self.transformer.wte(idxs)  # (B, T, d_model)
        # Position embeddings
        positions = torch.arange(0, T, dtype=torch.long, device=idxs.device)  # (T,)
        pos_embds = self.transformer.wpe(positions)  # (T, d_model)
        # Input to transformer blocks
        x = tok_embds + pos_embds  # (B, T, d_model)
        # Forward pass through transformer blocks
        for block in self.transformer.h:
            x = block(x)  # (B, T, d_model)
        # Final layer norm
        x = self.transformer.ln_f(x)  # (B, T, d_model)
        # Return logits
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                # Reshape to (B * T, vocab_size) and (B * T,), respectively
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
            )

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """
        Load pretrained GPT-2 model weights from Hugging Face.

        Pretty much copy-pasted directly from the build-nanogpt repo since this part
        wasn't worth implementing from scratch based on understanding imo.
        """
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        from transformers import GPT2LMHeadModel

        print(f"loading weights from pretrained gpt: {model_type}")

        config_args = {
            "gpt2": {"n_layers": 12, "n_heads": 12, "d_model": 768},  # 124M params
            "gpt2-medium": {
                "n_layers": 24,
                "n_heads": 16,
                "d_model": 1024,
            },  # 350M params
            "gpt2-large": {
                "n_layers": 36,
                "n_heads": 20,
                "d_model": 1280,
            },  # 774M params
            "gpt2-xl": {"n_layers": 48, "n_heads": 25, "d_model": 1600},  # 1558M params
        }[model_type]
        config_args["vocab_size"] = 50257  # always 50257 for GPT model checkpoints
        config_args["context_length"] = 1024  # always 1024 for GPT model checkpoints

        config = GPTConfig(**config_args)
        model = GPT(config)

        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith(".attn.bias")]

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith(".attn.masked_bias")]
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith(".attn.bias")]
        # The OpenAI checkpoints use a Conv1d module, but we use vanilla linear layers.
        # This means that we have to transpose some weights when we import them.
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]

        assert len(sd_keys_hf) == len(sd_keys), (
            f"Mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        )

        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizer(self, lr, weight_decay, device, verbose):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        decay_params, nodecay_params = [], []
        for p in trainable_params:
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)

        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and "cuda" in device

        if verbose:
            print(
                f"Number of decayed parameter tensors: {len(decay_params)}, "
                f"with {num_decay_params:,} parameters"
            )
            print(
                f"Number of non-decayed parameter tensors: {len(nodecay_params)}, "
                f"with {num_nodecay_params:,} parameters"
            )
            print(f"Using fused AdamW: {use_fused}")

        return torch.optim.AdamW(
            optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )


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
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_heads = config.n_heads

        # For masking;; not needed with flash attention
        # self.register_buffer(
        #     "bias",
        #     torch.tril(torch.ones(config.context_length, config.context_length)),
        # )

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

        # Vanilla scaled dot product attention
        # attn = (q @ k.transpose(-1, -2)) / math.sqrt(k.size(-1))  # (B, n_heads, T, T)
        # attn = attn.masked_fill(self.bias[:T, :T] == 0, -float("inf"))
        # attn = F.softmax(attn, dim=-1)
        # y = attn @ v  # (B, n_heads, T, hs)

        # Flash attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # Concatenate outputs of all self-attention heads
        y = y.transpose(1, 2).reshape(B, T, C)  # (B, T, C)

        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.d_model, 4 * config.d_model)
        self.gelu = nn.GELU(approximate="tanh")  # tanh approximation to match GPT-2
        self.c_proj = nn.Linear(4 * config.d_model, config.d_model)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, verbose):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes

        with open("input.txt", "r") as f:
            text = f.read()
        enc = tiktoken.get_encoding("gpt2")
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)

        if verbose:
            print(f"Loaded {len(self.tokens)} tokens")
            print(
                f"1 epoch = {len(self.tokens) // (B * T * self.num_processes)} "
                "batches per rank"
            )

        self.current_position = B * T * process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].reshape(B, T)
        y = buf[1:].reshape(B, T)
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_position = B * T * self.process_rank
        return x, y


if __name__ == "__main__":
    main()
