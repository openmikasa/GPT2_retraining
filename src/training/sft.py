"""
Supervised Fine-Tuning (SFT) for GPT-2 with chain-of-thought reasoning.
Trains the model to generate <think>/<answer> format responses.
"""

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.model.gpt import GPT, GPTConfig, load_pretrained_gpt2
from src.data.datasets import SFTDataset
from src.data.tokenizer import get_tokenizer


@dataclass
class SFTConfig:
    """SFT configuration."""
    # Model
    pretrained: str = "gpt2"
    n_layers: int = 12
    n_heads: int = 12
    n_embd: int = 768
    block_size: int = 1024
    vocab_size: int = 50257
    dropout: float = 0.1

    # Training
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-5
    min_learning_rate: float = 1e-6
    warmup_ratio: float = 0.1
    num_epochs: int = 3

    # Optimization
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0

    # Assessment
    assess_interval: int = 100
    log_interval: int = 10
    max_seq_length: int = 1024

    # Data
    data_path: str = "data/sft/train.jsonl"
    val_path: str = "data/sft/val.jsonl"

    # Checkpointing
    checkpoint_dir: str = "checkpoints/sft"

    # Reproducibility
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str) -> "SFTConfig":
        """Load config from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        flat = {}
        for section in ["model", "sft"]:
            if section in data:
                flat.update(data[section])

        # Map eval_interval to assess_interval
        if "eval_interval" in flat:
            flat["assess_interval"] = flat.pop("eval_interval")

        # Ensure numeric fields are properly typed (YAML may parse 1e-5 as string)
        float_fields = ["learning_rate", "min_learning_rate", "weight_decay", "beta1", "beta2", "warmup_ratio", "grad_clip", "dropout"]
        for field in float_fields:
            if field in flat and isinstance(flat[field], str):
                flat[field] = float(flat[field])

        return cls(**{k: v for k, v in flat.items() if hasattr(cls, k)})


def compute_loss_with_mask(
    model: GPT,
    input_ids: mx.array,
    labels: mx.array,
    ignore_index: int = -100,
) -> mx.array:
    """
    Compute cross-entropy loss, ignoring padding tokens.
    """
    logits, _ = model(input_ids)

    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    # Flatten
    B, T, V = shift_logits.shape
    shift_logits = shift_logits.reshape(-1, V)
    shift_labels = shift_labels.reshape(-1)

    # Create mask for non-padding tokens
    mask = shift_labels != ignore_index

    # Replace ignored indices with 0 (will be masked out anyway)
    shift_labels = mx.where(mask, shift_labels, mx.zeros_like(shift_labels))

    # Compute loss
    loss = nn.losses.cross_entropy(shift_logits, shift_labels, reduction='none')
    loss = mx.sum(loss * mask) / mx.sum(mask)

    return loss


def assess_model(
    model: GPT,
    dataset: SFTDataset,
    config: SFTConfig,
    num_batches: int = 50,
) -> Dict[str, float]:
    """
    Assess model on validation set.
    """
    losses = []

    for i, (input_ids, labels) in enumerate(dataset.iterate(config.batch_size)):
        if i >= num_batches:
            break

        loss = compute_loss_with_mask(model, input_ids, labels)
        losses.append(loss.item())

    return {
        "loss": np.mean(losses),
        "perplexity": np.exp(np.mean(losses)),
    }


def generate_samples(
    model: GPT,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> List[str]:
    """
    Generate responses for assessment.
    """
    responses = []

    for prompt in prompts:
        # Format as user prompt
        formatted = f"<|user|>\n{prompt}\n<|assistant|>\n"
        tokens = tokenizer.encode(formatted)
        input_ids = mx.array([tokens])

        # Generate
        generated = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=50,
            stop_tokens=[tokenizer.eos_token_id],
        )

        response = tokenizer.decode(generated[0].tolist())
        responses.append(response)

    return responses


def train(config: SFTConfig, resume_from: Optional[str] = None):
    """
    Main SFT training loop.
    """
    # Set seed
    mx.random.seed(config.seed)
    np.random.seed(config.seed)

    # Create checkpoint directory
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Load tokenizer
    tokenizer = get_tokenizer()

    # Load data
    print("Loading data...")
    train_dataset = SFTDataset(
        config.data_path,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
    )
    val_dataset = SFTDataset(
        config.val_path,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
        shuffle=False,
    )

    # Load pre-trained model
    print(f"Loading pre-trained {config.pretrained}...")
    if resume_from:
        # Resume from SFT checkpoint
        checkpoint = mx.load(resume_from)
        model_config = GPTConfig(**checkpoint["config"])
        model = GPT(model_config)
        model.load_weights(resume_from)
        start_epoch = checkpoint.get("epoch", 0)
        start_step = checkpoint.get("step", 0)
        # Extract config dict for saving
        model_config_dict = {
            "n_layers": model_config.n_layers,
            "n_heads": model_config.n_heads,
            "n_embd": model_config.n_embd,
            "block_size": model_config.block_size,
            "vocab_size": model_config.vocab_size,
            "dropout": model_config.dropout,
            "bias": model_config.bias,
        }
    else:
        # Load from HuggingFace
        model, model_config_dict = load_pretrained_gpt2(config.pretrained)
        start_epoch = 0
        start_step = 0

    # Helper to save config JSON alongside checkpoint
    def save_config(npz_path: str):
        config_path = npz_path.rsplit('.', 1)[0] + "_config.json"
        with open(config_path, 'w') as f:
            json.dump(model_config_dict, f, indent=2)

    print(f"Model parameters: {model.num_parameters():,}")

    # Calculate training steps
    steps_per_epoch = len(train_dataset) // config.batch_size
    total_steps = steps_per_epoch * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)

    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")

    # Create optimizer with weight decay
    optimizer = optim.AdamW(
        learning_rate=config.learning_rate,
        betas=[config.beta1, config.beta2],
        weight_decay=config.weight_decay,
    )

    # Loss function
    def loss_fn(model, input_ids, labels):
        return compute_loss_with_mask(model, input_ids, labels)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    # Learning rate schedule
    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return config.learning_rate * step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return config.min_learning_rate + (config.learning_rate - config.min_learning_rate) * (
            0.5 * (1 + math.cos(math.pi * progress))
        )

    # Training loop
    print("Starting SFT training...")
    best_val_loss = float("inf")
    global_step = start_step
    t0 = time.time()

    for epoch in range(start_epoch, config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")

        epoch_loss = 0.0
        num_batches = 0

        for batch_idx, (input_ids, labels) in enumerate(train_dataset.iterate(config.batch_size)):
            # Update learning rate
            lr = get_lr(global_step)
            optimizer.learning_rate = lr

            # Forward and backward
            loss, grads = loss_and_grad_fn(model, input_ids, labels)

            # Gradient clipping (flatten nested grad dict)
            flat_grads = tree_flatten(grads)
            grad_norm = sum(
                mx.sum(g ** 2).item() for _, g in flat_grads
            ) ** 0.5

            if config.grad_clip > 0 and grad_norm > config.grad_clip:
                clip_coef = config.grad_clip / (grad_norm + 1e-6)
                grads = tree_map(lambda g: g * clip_coef, grads)

            # Update
            optimizer.update(model, grads)

            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

            # Logging
            if global_step % config.log_interval == 0:
                avg_loss = epoch_loss / num_batches
                t1 = time.time()
                samples_per_sec = config.batch_size * config.log_interval / (t1 - t0)

                print(
                    f"  step {global_step}: loss {loss.item():.4f}, "
                    f"avg_loss {avg_loss:.4f}, lr {lr:.2e}, "
                    f"samples/sec {samples_per_sec:.1f}"
                )
                t0 = time.time()

            # Assessment
            if global_step % config.assess_interval == 0:
                val_metrics = assess_model(model, val_dataset, config)
                print(
                    f"  [assess] step {global_step}: "
                    f"val_loss {val_metrics['loss']:.4f}, "
                    f"perplexity {val_metrics['perplexity']:.2f}"
                )

                # Save best model
                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    save_path = os.path.join(config.checkpoint_dir, "best.npz")
                    flat_params = tree_flatten(model.parameters())
                    mx.savez(
                        save_path,
                        **{f"model.{k}": v for k, v in flat_params},
                        epoch=mx.array(epoch),
                        step=mx.array(global_step),
                    )
                    save_config(save_path)
                    print(f"  Saved best model to {save_path}")

        # End of epoch
        avg_epoch_loss = epoch_loss / num_batches
        print(f"Epoch {epoch + 1} complete. Average loss: {avg_epoch_loss:.4f}")

        # Save epoch checkpoint
        save_path = os.path.join(config.checkpoint_dir, f"epoch_{epoch + 1}.npz")
        flat_params = tree_flatten(model.parameters())
        mx.savez(
            save_path,
            **{f"model.{k}": v for k, v in flat_params},
            epoch=mx.array(epoch + 1),
            step=mx.array(global_step),
        )
        save_config(save_path)

    # Generate sample outputs
    print("\n" + "=" * 50)
    print("Generating sample outputs...")

    sample_prompts = [
        "What is 23 + 45?",
        "If I have 5 apples and give away 2, how many do I have?",
        "Calculate 12 * 8",
    ]

    responses = generate_samples(model, tokenizer, sample_prompts)
    for prompt, response in zip(sample_prompts, responses):
        print(f"\nPrompt: {prompt}")
        print(f"Response: {response}")

    # Save final model
    save_path = os.path.join(config.checkpoint_dir, "final.npz")
    flat_params = tree_flatten(model.parameters())
    mx.savez(
        save_path,
        **{f"model.{k}": v for k, v in flat_params},
        epoch=mx.array(config.num_epochs),
        step=mx.array(global_step),
    )
    save_config(save_path)
    print(f"\nSaved final model to {save_path}")

    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SFT on GPT-2")
    parser.add_argument("--config", type=str, default="configs/gpt2_124m.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    # Load config
    if os.path.exists(args.config):
        config = SFTConfig.from_yaml(args.config)
    else:
        print(f"Config file not found, using defaults")
        config = SFTConfig()

    # Train
    train(config, resume_from=args.resume)
