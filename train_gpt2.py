import logging
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import tiktoken
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

import hellaswag
from model import GPT, GPTConfig

# --- Logging --------------------------------------------------------------------------

logging_level = logging.INFO
logger = logging.getLogger(__name__)

metrics = logging.getLogger("metrics")

# --- Training config ------------------------------------------------------------------

total_batch_size = 524288  # Closest "nice" number to 0.5 M; 2 ** 19
B, T = 64, 1024

max_lr = 6e-4
min_factor = 0.1  # min_lr = max_lr * min_factor
warmup_steps = 715  # 375e6 // 2 ** 19 = 715; 375e6 is number of warmup tokens in GPT-3
max_steps = 19073  # 10e9 // 2 ** 19 = 19073; 10e9 is number of tokens we train on
weight_decay = 0.1

# --- Eval config ----------------------------------------------------------------------

val_loss_steps = 20  # Number of steps to take when computing val loss while training
num_return_sequences = 5  # Number of samples to generate periodically while training
max_length = 32  # Max length of generated response
top_k = 50  # For top-k sampling when generating response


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

    logging.basicConfig(
        level=logging_level if master_process else logging.WARNING,
        format="%(message)s",
    )

    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    metrics.propagate = False
    if master_process:
        fh = logging.FileHandler(os.path.join(log_dir, "metrics_log.txt"), mode="w")
        fh.setFormatter(logging.Formatter("%(message)s"))
        metrics.addHandler(fh)
    metrics.setLevel(logging.INFO)

    device_type = "cuda" if device.startswith("cuda") else device
    logger.info(f"Device (type): {device_type}")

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
    logger.info(f"Desired batch size: {total_batch_size}")
    logger.info(f"Number of gradient accumulation steps: {grad_accum_steps}")

    # --- Initialization ---------------------------------------------------------------

    train_loader = DataLoaderLite(
        B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="train"
    )
    val_loader = DataLoaderLite(
        B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="val"
    )

    model = GPT(GPTConfig(vocab_size=50304))
    model.to(device)
    raw_model = model
    model = torch.compile(model)  # Also basically doesn't do anything on MPS
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    optimizer = raw_model.configure_optimizer(
        lr=max_lr, weight_decay=weight_decay, device=device, verbose=master_process
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr_factor)

    # For sampling periodically while training
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode("hello, I'm a language model,")
    tokens = torch.tensor(tokens, dtype=torch.long)  # (8,)
    tokens = tokens.unsqueeze(dim=0).repeat(num_return_sequences, 1)  # (N, 8)
    xgen = tokens.to(device)

    # --- Training ---------------------------------------------------------------------

    def micro_step(sync_grads: bool):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        sync_ctx = model.no_sync() if (ddp and not sync_grads) else nullcontext()
        with sync_ctx:
            with torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=(device_type == "cuda"),
            ):
                _, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss.backward()
        return loss.detach()

    for step in range(max_steps):
        last_step = step == max_steps - 1

        # Validation set eval + checkpointing
        if step % 250 == 0 or last_step:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                for _ in range(val_loss_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    with torch.autocast(
                        device_type=device_type,
                        dtype=torch.bfloat16,
                        enabled=(device_type == "cuda"),
                    ):
                        _, loss = model(x, y)
                    loss = loss / val_loss_steps
                    val_loss_accum += loss
            if ddp:
                dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
            val_loss = val_loss_accum.item()
            logger.info(f"val loss: {val_loss:.4f}")
            metrics.info(f"{step} val {val_loss:.4f}")

            if master_process and ((step > 0 and step % 5000 == 0) or last_step):
                checkpoint_path = os.path.join(log_dir, f"model_{step:05d}.pt")
                checkpoint = {
                    "model_state": raw_model.state_dict(),
                    "model_config": raw_model.config,
                    "optimizer_state": optimizer.state_dict(),
                    "step": step,
                    "val_loss": val_loss,
                    "train_loader_state": {
                        "current_shard": train_loader.current_shard,
                        "current_position": train_loader.current_position,  # rank 0's position
                    },
                    "rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state()
                    if torch.cuda.is_available()
                    else None,
                }
                torch.save(checkpoint, checkpoint_path)

        # Generating responses
        if master_process and ((step > 0 and step % 250 == 0) or last_step):
            model.eval()
            sample_rng = torch.Generator(device=device).manual_seed(42 + ddp_rank)
            # Note that Karpathy's approach should work even if we compile, as long as
            # we do raw_model(xgen) instead of model(xgen), and raw_model points to the
            # uncompiled model.
            responses = raw_model.generate(xgen, max_length, top_k, sample_rng)
            for i, row in enumerate(responses.tolist()):
                logger.info(f"sample {i}: {enc.decode(row)}")

        # Hellaswag eval
        if step % 250 == 0 or last_step:
            num_correct_norm = 0
            num_total = 0
            for i, example in enumerate(hellaswag.iterate_examples("val")):
                # To prevent different processes from working on the same example
                if i % ddp_world_size != ddp_rank:
                    continue
                _, tokens, mask, label = hellaswag.render_example(example)
                tokens = tokens.to(device)
                mask = mask.to(device)
                with torch.no_grad():
                    with torch.autocast(
                        device_type=device_type,
                        dtype=torch.bfloat16,
                        enabled=(device_type == "cuda"),
                    ):
                        # TODO: Check if this works. If not, switch from model to raw_model
                        logits, loss = model(tokens)
                    pred_norm = hellaswag.get_most_likely_row(tokens, mask, logits)
                num_total += 1
                num_correct_norm += int(pred_norm == label)
            if ddp:
                num_total = torch.tensor(num_total, dtype=torch.long, device=device)
                num_correct_norm = torch.tensor(
                    num_correct_norm, dtype=torch.long, device=device
                )
                dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
                dist.all_reduce(num_correct_norm, op=dist.ReduceOp.SUM)
                num_total = num_total.item()
                num_correct_norm = num_correct_norm.item()
            acc_norm = num_correct_norm / num_total
            logger.info(
                f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}"
            )
            metrics.info(f"{step} hella {acc_norm:.4f}")

        model.train()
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

        train_loss = loss_accum.item()
        logger.info(
            f"step: {step} | "
            f"loss: {train_loss:.6f} | "
            f"lr: {lr:.4e} | "
            f"norm: {norm:.4f} | "
            f"dt: {dt_ms:.2f} ms | "
            f"token throughput: {tok_per_sec:.2f} tok/sec"
        )
        metrics.info(f"{step} train {train_loss:.6f}")

    # --- Cleanup ----------------------------------------------------------------------

    if ddp:
        destroy_process_group()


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


def load_tokens(filename):
    npt = np.load(filename)
    npt = npt.astype(np.int32)  # added after video
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt


class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {"train", "val"}

        # get the shard filenames
        data_root = "edu_fineweb10B"
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shards found for split {split}"
        if process_rank == 0:
            print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        # state, init at shard zero
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = (buf[:-1]).view(B, T)  # inputs
        y = (buf[1:]).view(B, T)  # targets
        # advance the position in the tensor
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, advance to next shard
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank
        return x, y

    def set_state(self, current_shard, rank0_position):
        self.current_shard = current_shard
        self.tokens = load_tokens(self.shards[current_shard])
        self.current_position = rank0_position + self.B * self.T * self.process_rank


if __name__ == "__main__":
    main()
