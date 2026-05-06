"""
Pre-training loop for small GPT model using MLX.
Trains a model from scratch on text data.
"""

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from tqdm import tqdm

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.model.gpt import GPT, GPTConfig
from src.data.datasets import PretrainDataset
from src.data.tokenizer import get_tokenizer


@dataclass
class TrainConfig:
    """Training configuration."""
    # Model
    n_layers: int = 6
    n_heads: int = 6
    n_embd: int = 384
    block_size: int = 512
    vocab_size: int = 50257
    dropout: float = 0.1

    # Training
    batch_size: int = 32
    gradient_accumulation_steps: int = 4
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    warmup_iters: int = 500
    max_iters: int = 5000
    lr_decay_iters: int = 5000

    # Optimization
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Assessment
    assess_interval: int = 250
    assess_iters: int = 100
    log_interval: int = 10

    # Checkpointing
    checkpoint_interval: int = 1000
    checkpoint_time_interval: int = 7200  # Time-based checkpointing in seconds (default 2 hours)
    checkpoint_dir: str = "checkpoints/small_50m"

    # Data
    train_path: str = "data/pretrain/train.bin"
    val_path: str = "data/pretrain/val.bin"

    # Reproducibility
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        """Load config from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        # Flatten nested config
        flat = {}
        for section in ["model", "training", "data"]:
            if section in data:
                flat.update(data[section])

        # Map eval_interval to assess_interval
        if "eval_interval" in flat:
            flat["assess_interval"] = flat.pop("eval_interval")
        if "eval_iters" in flat:
            flat["assess_iters"] = flat.pop("eval_iters")

        return cls(**{k: v for k, v in flat.items() if hasattr(cls, k)})


def get_lr_schedule(
    step: int,
    warmup_iters: int,
    lr_decay_iters: int,
    learning_rate: float,
    min_learning_rate: float,
) -> float:
    """
    Cosine learning rate schedule with warmup.
    """
    # Warmup phase
    if step < warmup_iters:
        return learning_rate * step / warmup_iters

    # Decay phase
    if step > lr_decay_iters:
        return min_learning_rate

    # Cosine decay
    decay_ratio = (step - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_learning_rate + coeff * (learning_rate - min_learning_rate)


def estimate_loss(
    model: GPT,
    train_data: PretrainDataset,
    val_data: PretrainDataset,
    config: TrainConfig,
) -> dict:
    """
    Estimate loss on train and validation sets.
    """
    results = {}

    for split, dataset in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(config.assess_iters):
            x, y = dataset.get_batch(config.batch_size)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[split] = np.mean(losses)

    return results


def train(config: TrainConfig, resume_from: Optional[str] = None):
    """
    Main pre-training loop.

    Args:
        config: Training configuration
        resume_from: Path to checkpoint to resume from
    """
    # Set seed
    mx.random.seed(config.seed)
    np.random.seed(config.seed)

    # Create checkpoint directory
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Load data
    print("Loading data...")
    train_data = PretrainDataset(config.train_path, config.block_size)
    val_data = PretrainDataset(config.val_path, config.block_size)

    # Create model
    print("Creating model...")
    model_config = GPTConfig(
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        n_embd=config.n_embd,
        block_size=config.block_size,
        vocab_size=config.vocab_size,
        dropout=config.dropout,
    )
    model = GPT(model_config)
    print(f"Model parameters: {model.num_parameters():,}")

    # Create optimizer
    optimizer = optim.AdamW(
        learning_rate=config.learning_rate,
        betas=[config.beta1, config.beta2],
        weight_decay=config.weight_decay,
    )

    # Resume from checkpoint if provided
    start_iter = 0
    if resume_from:
        print(f"Resuming from {resume_from}")
        checkpoint = mx.load(resume_from)
        # Extract model weights (keys starting with "model.")
        model_weights = {k[6:]: v for k, v in checkpoint.items() if k.startswith("model.")}
        model.load_weights(list(model_weights.items()))
        # Get iteration number
        if "iter" in checkpoint:
            start_iter = int(checkpoint["iter"].item()) + 1
        print(f"Loaded checkpoint, resuming from iteration {start_iter}")

    # Loss and gradient function
    def loss_fn(model, x, y):
        _, loss = model(x, y)
        return loss

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    # Training loop
    print(f"Starting training from iteration {start_iter}...")
    best_val_loss = float("inf")
    running_loss = 0.0
    num_tokens = 0

    t0 = time.time()
    last_checkpoint_time = time.time()  # Track time-based checkpointing
    training_start_time = time.time()

    pbar = tqdm(range(start_iter, config.max_iters),
                initial=start_iter,
                total=config.max_iters,
                desc="Training",
                unit="iter")
    for iter_num in pbar:
        # Update learning rate
        lr = get_lr_schedule(
            iter_num,
            config.warmup_iters,
            config.lr_decay_iters,
            config.learning_rate,
            config.min_learning_rate,
        )
        optimizer.learning_rate = lr

        # Gradient accumulation
        total_loss = 0.0
        for micro_step in range(config.gradient_accumulation_steps):
            x, y = train_data.get_batch(config.batch_size)
            loss, grads = loss_and_grad_fn(model, x, y)
            total_loss += loss.item()

            # Accumulate gradients (handle nested dict structure)
            if micro_step == 0:
                accumulated_grads = grads
            else:
                def add_grads(d1, d2):
                    """Recursively add nested gradient dicts."""
                    result = {}
                    for k in d1:
                        if isinstance(d1[k], dict):
                            result[k] = add_grads(d1[k], d2[k])
                        elif isinstance(d1[k], mx.array):
                            result[k] = d1[k] + d2[k]
                        else:
                            result[k] = d1[k]  # Keep non-array values as-is
                    return result
                accumulated_grads = add_grads(accumulated_grads, grads)

        # Average gradients (handle nested dict structure)
        def scale_grads(d, factor):
            """Recursively scale nested gradient dicts."""
            result = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    result[k] = scale_grads(v, factor)
                elif isinstance(v, mx.array):
                    result[k] = v * factor
                else:
                    result[k] = v  # Keep non-array values as-is
            return result
        accumulated_grads = scale_grads(accumulated_grads, 1.0 / config.gradient_accumulation_steps)
        avg_loss = total_loss / config.gradient_accumulation_steps

        # Update progress bar with current loss and lr
        pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")

        # Gradient clipping (handle nested dict structure)
        def compute_grad_norm(d):
            """Recursively compute gradient norm from nested dict."""
            total = 0.0
            for v in d.values():
                if isinstance(v, dict):
                    total += compute_grad_norm(v)
                elif isinstance(v, mx.array):
                    total += mx.sum(v ** 2).item()
            return total
        grad_norm = compute_grad_norm(accumulated_grads) ** 0.5

        if config.grad_clip > 0:
            clip_coef = config.grad_clip / (grad_norm + 1e-6)
            if clip_coef < 1:
                accumulated_grads = scale_grads(accumulated_grads, clip_coef)

        # Update weights
        optimizer.update(model, accumulated_grads)
        # Force synchronization of lazy computation (handle nested params)
        def sync_params(d):
            for v in d.values():
                if isinstance(v, dict):
                    sync_params(v)
                elif isinstance(v, mx.array) and v.size == 1:
                    _ = v.item()
        sync_params(model.parameters())

        # Logging
        running_loss += avg_loss
        num_tokens += config.batch_size * config.block_size * config.gradient_accumulation_steps

        if iter_num % config.log_interval == 0:
            t1 = time.time()
            dt = t1 - t0
            tokens_per_sec = num_tokens / dt

            print(
                f"iter {iter_num}: loss {avg_loss:.4f}, "
                f"lr {lr:.2e}, "
                f"grad_norm {grad_norm:.2f}, "
                f"tokens/sec {tokens_per_sec:.0f}"
            )

            running_loss = 0.0
            num_tokens = 0
            t0 = time.time()

        # Assessment
        if iter_num > 0 and iter_num % config.assess_interval == 0:
            losses = estimate_loss(model, train_data, val_data, config)
            print(
                f"iter {iter_num}: "
                f"train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )

            # Save best model
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_path = os.path.join(config.checkpoint_dir, "best.npz")
                flat_params = tree_flatten(model.parameters())
                mx.savez(
                    save_path,
                    **{f"model.{k}": v for k, v in flat_params},
                )
                # Save config as JSON separately
                config_path = os.path.join(config.checkpoint_dir, "best_config.json")
                with open(config_path, "w") as f:
                    json.dump(model_config.__dict__, f)
                print(f"Saved best model to {save_path}")

        # Checkpointing (iteration-based)
        if iter_num > 0 and iter_num % config.checkpoint_interval == 0:
            save_path = os.path.join(config.checkpoint_dir, f"iter_{iter_num}.npz")
            flat_params = tree_flatten(model.parameters())
            mx.savez(
                save_path,
                **{f"model.{k}": v for k, v in flat_params},
                iter=mx.array(iter_num),
            )
            # Save config as JSON separately
            config_path = os.path.join(config.checkpoint_dir, f"iter_{iter_num}_config.json")
            with open(config_path, "w") as f:
                json.dump(model_config.__dict__, f)
            print(f"Saved checkpoint to {save_path}")
            last_checkpoint_time = time.time()

        # Time-based checkpointing (every checkpoint_time_interval seconds)
        elif time.time() - last_checkpoint_time >= config.checkpoint_time_interval:
            elapsed_hours = (time.time() - training_start_time) / 3600
            save_path = os.path.join(config.checkpoint_dir, f"time_{elapsed_hours:.1f}h_iter_{iter_num}.npz")
            flat_params = tree_flatten(model.parameters())
            mx.savez(
                save_path,
                **{f"model.{k}": v for k, v in flat_params},
                iter=mx.array(iter_num),
            )
            config_path = os.path.join(config.checkpoint_dir, f"time_{elapsed_hours:.1f}h_iter_{iter_num}_config.json")
            with open(config_path, "w") as f:
                json.dump(model_config.__dict__, f)
            print(f"Saved time-based checkpoint to {save_path} ({elapsed_hours:.1f}h elapsed)")
            last_checkpoint_time = time.time()

    pbar.close()

    # Final assessment
    losses = estimate_loss(model, train_data, val_data, config)
    print(f"Final: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Save final model
    save_path = os.path.join(config.checkpoint_dir, "final.npz")
    flat_params = tree_flatten(model.parameters())
    mx.savez(
        save_path,
        **{f"model.{k}": v for k, v in flat_params},
    )
    # Save config as JSON separately
    config_path = os.path.join(config.checkpoint_dir, "final_config.json")
    with open(config_path, "w") as f:
        json.dump(model_config.__dict__, f)
    print(f"Saved final model to {save_path}")

    return model


def generate_samples(
    model: GPT,
    tokenizer,
    prompts: list,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 40,
):
    """Generate text samples from the model."""
    for prompt in prompts:
        tokens = tokenizer.encode(prompt)
        input_ids = mx.array([tokens])

        generated = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

        output = tokenizer.decode(generated[0].tolist())
        print(f"\nPrompt: {prompt}")
        print(f"Generated: {output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pre-train small GPT model")
    parser.add_argument("--config", type=str, default="configs/small_50m.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    # Load config
    if os.path.exists(args.config):
        config = TrainConfig.from_yaml(args.config)
    else:
        print(f"Config file not found, using defaults")
        config = TrainConfig()

    # Train
    model = train(config, resume_from=args.resume)

    # Generate samples
    print("\n" + "=" * 50)
    print("Generating samples...")
    tokenizer = get_tokenizer()
    prompts = [
        "The meaning of life is",
        "Once upon a time",
        "The quick brown fox",
    ]
    generate_samples(model, tokenizer, prompts)
