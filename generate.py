#!/usr/bin/env python3
"""Simple script to generate text from a trained model."""

import argparse
import json
import os
import mlx.core as mx
from src.model.gpt import GPT, GPTConfig
from src.data.tokenizer import get_tokenizer
from src.training.pretrain import generate_samples


def load_config_from_checkpoint(checkpoint_path: str) -> GPTConfig:
    """Load the config JSON that corresponds to a checkpoint file."""
    # Derive config path: final.npz -> final_config.json
    base = checkpoint_path.rsplit('.', 1)[0]  # Remove .npz
    config_path = f"{base}_config.json"

    if os.path.exists(config_path):
        with open(config_path) as f:
            config_dict = json.load(f)
        print(f"Loaded config from {config_path}")
        return GPTConfig(**config_dict)
    else:
        print(f"Warning: No config found at {config_path}, using defaults")
        return GPTConfig()


def main():
    parser = argparse.ArgumentParser(description="Generate text from trained model")
    parser.add_argument("prompt", type=str, help="The prompt to generate from")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/small_50m/final.npz",
                        help="Path to checkpoint file")
    parser.add_argument("--max-tokens", type=int, default=100, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    args = parser.parse_args()

    # Load config from checkpoint's config file
    config = load_config_from_checkpoint(args.checkpoint)
    model = GPT(config)

    # Load weights
    checkpoint = mx.load(args.checkpoint)
    model_weights = {k[6:]: v for k, v in checkpoint.items() if k.startswith('model.')}
    model.load_weights(list(model_weights.items()))

    tokenizer = get_tokenizer()
    generate_samples(model, tokenizer, [args.prompt],
                     max_new_tokens=args.max_tokens, temperature=args.temperature)


if __name__ == "__main__":
    main()
