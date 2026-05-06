#!/usr/bin/env python3
"""
Supervised Fine-Tuning (SFT) script.
Fine-tunes GPT-2 on chain-of-thought math reasoning data.
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.sft import train, SFTConfig, generate_samples
from src.data.tokenizer import get_tokenizer


def main():
    parser = argparse.ArgumentParser(description="SFT on GPT-2")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gpt2_124m.yaml",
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
        help="Quick run with reduced epochs for testing",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 2: Supervised Fine-Tuning (SFT) on GPT-2")
    print("=" * 60)

    # Load or create config
    if os.path.exists(args.config):
        config = SFTConfig.from_yaml(args.config)
        print(f"Loaded config from {args.config}")
    else:
        print(f"Config file not found, using defaults")
        config = SFTConfig()

    # Quick mode adjustments
    if args.quick:
        print("\nQuick mode enabled - reduced training")
        config.num_epochs = 1
        config.assess_interval = 20
        config.log_interval = 5

    # Print config summary
    print(f"\nModel: {config.pretrained}")
    print(f"  Layers: {config.n_layers}")
    print(f"  Heads: {config.n_heads}")
    print(f"  Embedding dim: {config.n_embd}")

    print(f"\nTraining config:")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Max sequence length: {config.max_seq_length}")

    # Check for data
    if not os.path.exists(config.data_path):
        print(f"\nError: SFT data not found at {config.data_path}")
        print("Please run: python scripts/01_prepare_data.py --task sft")
        return 1

    # Train
    print("\n" + "-" * 60)
    print("Starting SFT training...")
    print("-" * 60)
    print("\nThis will:")
    print("  1. Load pre-trained GPT-2 from HuggingFace")
    print("  2. Fine-tune on chain-of-thought math examples")
    print("  3. Teach the model to use <think>/<answer> format")

    try:
        model = train(config, resume_from=args.resume)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        return 1
    except Exception as e:
        print(f"\nTraining failed: {e}")
        raise

    # Generate sample outputs
    print("\n" + "=" * 60)
    print("Testing SFT model on sample problems...")
    print("=" * 60)

    tokenizer = get_tokenizer()
    test_prompts = [
        "What is 15 + 27?",
        "If a book costs $12 and I have $50, how many books can I buy?",
        "What is 8 times 7?",
        "I have 24 apples and want to share them equally among 6 friends. How many does each get?",
    ]

    responses = generate_samples(model, tokenizer, test_prompts)

    print("\n" + "=" * 60)
    print("Phase 2 Complete!")
    print("=" * 60)
    print(f"\nCheckpoints saved to: {config.checkpoint_dir}")
    print(f"Best model: {config.checkpoint_dir}/best.npz")
    print(f"\nNext step: Run phase 3 (RL) with:")
    print("  python scripts/04_train_rl.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
