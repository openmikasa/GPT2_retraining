#!/usr/bin/env python3
"""
Data preparation script.
Downloads and prepares data for pre-training, SFT, and RL.
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.datasets import (
    prepare_pretrain_data,
    prepare_sft_data,
    prepare_rl_data,
)


def main():
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument(
        "--task",
        type=str,
        choices=["pretrain", "sft", "rl", "all"],
        default="all",
        help="Which data to prepare",
    )
    parser.add_argument(
        "--pretrain-samples",
        type=int,
        default=100000,
        help="Number of samples for pre-training (default: 100K)",
    )
    parser.add_argument(
        "--sft-samples",
        type=int,
        default=1000,
        help="Number of SFT examples (default: 1000)",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use small dataset for quick testing",
    )
    args = parser.parse_args()

    # Adjust sizes for small mode
    if args.small:
        pretrain_samples = 1000
        sft_samples = 100
        print("Using small dataset for quick testing")
    else:
        pretrain_samples = args.pretrain_samples
        sft_samples = args.sft_samples

    # Create data directories
    os.makedirs("data/pretrain", exist_ok=True)
    os.makedirs("data/sft", exist_ok=True)
    os.makedirs("data/rl", exist_ok=True)

    if args.task in ["pretrain", "all"]:
        print("\n" + "=" * 50)
        print("Preparing pre-training data...")
        print("=" * 50)
        try:
            prepare_pretrain_data(
                output_dir="data/pretrain",
                num_samples=pretrain_samples,
            )
        except Exception as e:
            print(f"Error preparing pre-training data: {e}")
            print("You may need to install 'datasets': pip install datasets")
            if args.task == "pretrain":
                return 1

    if args.task in ["sft", "all"]:
        print("\n" + "=" * 50)
        print("Preparing SFT data...")
        print("=" * 50)
        try:
            prepare_sft_data(
                output_dir="data/sft",
                num_examples=sft_samples,
            )
        except Exception as e:
            print(f"Error preparing SFT data: {e}")
            print("You may need to install 'datasets': pip install datasets")
            if args.task == "sft":
                return 1

    if args.task in ["rl", "all"]:
        print("\n" + "=" * 50)
        print("Preparing RL data...")
        print("=" * 50)
        try:
            prepare_rl_data(output_dir="data/rl")
        except Exception as e:
            print(f"Error preparing RL data: {e}")
            print("You may need to install 'datasets': pip install datasets")
            if args.task == "rl":
                return 1

    print("\n" + "=" * 50)
    print("Data preparation complete!")
    print("=" * 50)

    # Print summary
    print("\nData locations:")
    if args.task in ["pretrain", "all"]:
        print(f"  Pre-training: data/pretrain/")
    if args.task in ["sft", "all"]:
        print(f"  SFT: data/sft/")
    if args.task in ["rl", "all"]:
        print(f"  RL: data/rl/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
