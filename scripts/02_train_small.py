#!/usr/bin/env python3
"""
Small model pre-training script.
Trains a 50M parameter GPT model from scratch.
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.pretrain import train, TrainConfig, generate_samples
from src.data.tokenizer import get_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train small GPT model from scratch")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/small_50m.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick run with reduced iterations for testing",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 1: Small Model Pre-training (50M parameters)")
    print("=" * 60)

    # Load or create config
    if os.path.exists(args.config):
        config = TrainConfig.from_yaml(args.config)
        print(f"Loaded config from {args.config}")
    else:
        print(f"Config file not found, using defaults")
        config = TrainConfig()

    # Quick mode adjustments
    if args.quick:
        print("\nQuick mode enabled - reduced iterations")
        config.max_iters = 100
        config.assess_interval = 25
        config.checkpoint_interval = 50
        config.log_interval = 5

    # Print config summary
    print(f"\nModel config:")
    print(f"  Layers: {config.n_layers}")
    print(f"  Heads: {config.n_heads}")
    print(f"  Embedding dim: {config.n_embd}")
    print(f"  Block size: {config.block_size}")
    print(f"  Vocab size: {config.vocab_size}")

    print(f"\nTraining config:")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Max iterations: {config.max_iters}")

    # Check for data
    if not os.path.exists(config.train_path):
        print(f"\nError: Training data not found at {config.train_path}")
        print("Please run: python scripts/01_prepare_data.py --task pretrain")
        return 1

    # Train
    print("\n" + "-" * 60)
    print("Starting training...")
    print("-" * 60)

    try:
        model = train(config, resume_from=args.resume)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        return 1
    except Exception as e:
        print(f"\nTraining failed: {e}")
        raise

    # Generate samples
    print("\n" + "=" * 60)
    print("Generating samples from trained model...")
    print("=" * 60)

    tokenizer = get_tokenizer()
    prompts = [
        "The meaning of life is",
        "Once upon a time, there was a",
        "In mathematics, we can prove that",
        "The quick brown fox jumps over",
    ]

    generate_samples(model, tokenizer, prompts)

    print("\n" + "=" * 60)
    print("Phase 1 Complete!")
    print("=" * 60)
    print(f"\nCheckpoints saved to: {config.checkpoint_dir}")
    print(f"Best model: {config.checkpoint_dir}/best.npz")
    print(f"\nNext step: Run phase 2 (SFT) with:")
    print("  python scripts/03_train_sft.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
