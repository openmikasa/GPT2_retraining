#!/usr/bin/env python3
"""
GRPO RL training script.
Trains the model using Group Relative Policy Optimization.
Supports ablation studies for experimentation.
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.grpo import train_grpo, run_ablations, GRPOConfig


def main():
    parser = argparse.ArgumentParser(description="GRPO RL Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gpt2_124m.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to SFT model checkpoint (overrides config)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick run with reduced steps for testing",
    )

    # Ablation options
    parser.add_argument(
        "--ablations",
        action="store_true",
        help="Run all ablation studies",
    )
    parser.add_argument(
        "--ablation",
        type=str,
        choices=[
            "accuracy_only",
            "high_format",
            "low_kl",
            "high_kl",
            "more_samples",
            "high_temp",
            "low_temp",
        ],
        default=None,
        help="Run specific ablation study",
    )

    # Override hyperparameters for custom ablations
    parser.add_argument("--accuracy-weight", type=float, default=None)
    parser.add_argument("--format-weight", type=float, default=None)
    parser.add_argument("--kl-coef", type=float, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)

    args = parser.parse_args()

    print("=" * 60)
    print("Phase 3: Reinforcement Learning with GRPO")
    print("=" * 60)

    # Load or create config
    if os.path.exists(args.config):
        config = GRPOConfig.from_yaml(args.config)
        print(f"Loaded config from {args.config}")
    else:
        print(f"Config file not found, using defaults")
        config = GRPOConfig()

    # Override model path if provided
    if args.model:
        config.model_path = args.model
        config.ref_model_path = args.model

    # Quick mode adjustments
    if args.quick:
        print("\nQuick mode enabled - reduced training")
        config.total_steps = 50
        config.assess_interval = 10
        config.log_interval = 5
        config.save_interval = 25
        config.samples_per_question = 4

    # Apply custom hyperparameter overrides
    if args.accuracy_weight is not None:
        config.accuracy_weight = args.accuracy_weight
    if args.format_weight is not None:
        config.format_weight = args.format_weight
    if args.kl_coef is not None:
        config.kl_coefficient = args.kl_coef
    if args.samples is not None:
        config.samples_per_question = args.samples
    if args.temperature is not None:
        config.temperature = args.temperature

    # Check for SFT model
    if not os.path.exists(config.model_path):
        print(f"\nError: SFT model not found at {config.model_path}")
        print("Please run SFT first: python scripts/03_train_sft.py")
        return 1

    # Check for data
    if not os.path.exists(config.data_path):
        print(f"\nError: RL data not found at {config.data_path}")
        print("Please run: python scripts/01_prepare_data.py --task rl")
        return 1

    # Print config summary
    print(f"\nGRPO config:")
    print(f"  Model: {config.model_path}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  KL coefficient: {config.kl_coefficient}")
    print(f"  Samples per question (G): {config.samples_per_question}")
    print(f"  Temperature: {config.temperature}")
    print(f"  Total steps: {config.total_steps}")

    print(f"\nReward config:")
    print(f"  Accuracy weight: {config.accuracy_weight}")
    print(f"  Format weight: {config.format_weight}")

    # Run training
    print("\n" + "-" * 60)

    if args.ablations:
        print("Running ablation studies...")
        print("-" * 60)
        print("\nThis will run multiple experiments with different hyperparameters")
        print("to help you understand how each component affects training.")
        print("\nAblations to run:")
        print("  1. default - baseline configuration")
        print("  2. accuracy_only - no format reward")
        print("  3. high_format - increased format reward weight")
        print("  4. low_kl - more exploration (lower KL penalty)")
        print("  5. high_kl - less exploration (higher KL penalty)")
        print("  6. more_samples - 16 samples per question")
        print("  7. high_temp - higher sampling temperature")
        print("  8. low_temp - lower sampling temperature")

        try:
            results = run_ablations(config)
        except KeyboardInterrupt:
            print("\n\nAblations interrupted by user")
            return 1

    elif args.ablation:
        print(f"Running ablation: {args.ablation}")
        print("-" * 60)

        ablation_configs = {
            "accuracy_only": {"accuracy_weight": 1.0, "format_weight": 0.0},
            "high_format": {"accuracy_weight": 1.0, "format_weight": 0.5},
            "low_kl": {"kl_coefficient": 0.0001},
            "high_kl": {"kl_coefficient": 0.01},
            "more_samples": {"samples_per_question": 16},
            "high_temp": {"temperature": 1.2},
            "low_temp": {"temperature": 0.7},
        }

        config = config.with_ablation(args.ablation, **ablation_configs[args.ablation])

        try:
            model, metrics = train_grpo(config)
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")
            return 1

    else:
        print("Starting GRPO training...")
        print("-" * 60)
        print("\nThis will:")
        print("  1. Load the SFT model as policy and reference")
        print("  2. Generate multiple responses per question")
        print("  3. Compute rewards (accuracy + format)")
        print("  4. Update policy using group-relative advantages")
        print("\nWatch for emergent behaviors:")
        print("  - Increasing response length")
        print("  - Self-verification patterns ('let me check', 'wait')")
        print("  - Improved accuracy on validation set")

        try:
            model, metrics = train_grpo(config)
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")
            return 1
        except Exception as e:
            print(f"\nTraining failed: {e}")
            raise

    print("\n" + "=" * 60)
    print("Phase 3 Complete!")
    print("=" * 60)
    print(f"\nCheckpoints saved to: {config.checkpoint_dir}")
    print(f"Metrics log: {config.checkpoint_dir}/metrics.json")
    print(f"\nNext step: Run assessment with:")
    print("  python scripts/assess.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
