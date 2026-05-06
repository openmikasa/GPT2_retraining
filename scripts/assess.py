#!/usr/bin/env python3
"""
Model assessment script.
Tests trained models on GSM8K and analyzes emergent behaviors.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx
import numpy as np

from src.model.gpt import GPT, GPTConfig
from src.data.datasets import RLDataset
from src.data.tokenizer import get_tokenizer
from src.rewards.math_reward import accuracy_reward, count_verification_patterns
from src.rewards.format_reward import format_reward, detailed_format_check


def load_model(checkpoint_path: str) -> GPT:
    """Load model from checkpoint."""
    checkpoint = mx.load(checkpoint_path)

    # Extract config
    config_dict = checkpoint.get("config", {})
    if isinstance(config_dict, mx.array):
        config_dict = {}

    config = GPTConfig(**config_dict) if config_dict else GPTConfig.from_name("gpt2")
    model = GPT(config)
    model.load_weights(checkpoint_path)

    return model


def assess_model(
    model: GPT,
    tokenizer,
    dataset: RLDataset,
    num_samples: int = 100,
    temperature: float = 0.7,
    max_length: int = 512,
    verbose: bool = False,
) -> Dict:
    """
    Assess model on a dataset.

    Returns:
        Dictionary of metrics
    """
    results = {
        "total": 0,
        "correct": 0,
        "format_valid": 0,
        "responses": [],
        "lengths": [],
        "verification_counts": [],
        "reflection_counts": [],
    }

    problems = dataset.get_batch(num_samples)

    for i, problem in enumerate(problems):
        prompt_ids = mx.array([problem["prompt_ids"]])

        # Generate response
        generated = model.generate(
            prompt_ids,
            max_new_tokens=max_length,
            temperature=temperature,
            top_k=50,
            stop_tokens=[tokenizer.eos_token_id],
        )

        prompt_len = prompt_ids.shape[1]
        response_ids = generated[:, prompt_len:]
        response = tokenizer.decode(response_ids[0].tolist())

        # Assess
        acc = accuracy_reward(response, problem["answer"])
        fmt = format_reward(response)
        patterns = count_verification_patterns(response)

        results["total"] += 1
        results["correct"] += acc
        results["format_valid"] += (1 if fmt == 1.0 else 0)
        results["lengths"].append(len(response))
        results["verification_counts"].append(patterns["verification"])
        results["reflection_counts"].append(patterns["reflection"])

        results["responses"].append({
            "question": problem["question"],
            "expected": problem["answer"],
            "response": response,
            "correct": bool(acc),
            "format_valid": fmt == 1.0,
            "length": len(response),
            "patterns": patterns,
        })

        if verbose and i < 5:
            print(f"\n--- Example {i + 1} ---")
            print(f"Q: {problem['question'][:100]}...")
            print(f"Expected: {problem['answer']}")
            print(f"Response: {response[:200]}...")
            print(f"Correct: {bool(acc)}, Format: {fmt:.2f}")

    # Compute aggregate metrics
    results["accuracy"] = results["correct"] / results["total"]
    results["format_rate"] = results["format_valid"] / results["total"]
    results["avg_length"] = np.mean(results["lengths"])
    results["avg_verification"] = np.mean(results["verification_counts"])
    results["avg_reflection"] = np.mean(results["reflection_counts"])

    return results


def compare_checkpoints(
    checkpoint_dir: str,
    tokenizer,
    dataset: RLDataset,
    num_samples: int = 100,
) -> Dict:
    """
    Compare multiple checkpoints to track training progress.
    """
    checkpoints = []

    # Find all checkpoints
    for f in sorted(os.listdir(checkpoint_dir)):
        if f.startswith("step_") and f.endswith(".npz"):
            step = int(f.split("_")[1].split(".")[0])
            checkpoints.append((step, os.path.join(checkpoint_dir, f)))

    # Add best and final
    for name in ["best.npz", "final.npz"]:
        path = os.path.join(checkpoint_dir, name)
        if os.path.exists(path):
            checkpoints.append((name, path))

    results = {}

    for step_or_name, path in checkpoints:
        print(f"Assessing checkpoint: {step_or_name}")
        model = load_model(path)
        metrics = assess_model(model, tokenizer, dataset, num_samples, verbose=False)

        results[str(step_or_name)] = {
            "accuracy": metrics["accuracy"],
            "format_rate": metrics["format_rate"],
            "avg_length": metrics["avg_length"],
            "avg_verification": metrics["avg_verification"],
            "avg_reflection": metrics["avg_reflection"],
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Assess trained models")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/rl/best.npz",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--compare-dir",
        type=str,
        default=None,
        help="Directory to compare multiple checkpoints",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/rl/val.jsonl",
        help="Path to assessment data",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of samples to assess",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print example outputs",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results to JSON file",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Model Assessment")
    print("=" * 60)

    # Load tokenizer and data
    tokenizer = get_tokenizer()

    if not os.path.exists(args.data):
        print(f"Error: Data not found at {args.data}")
        print("Please run: python scripts/01_prepare_data.py --task rl")
        return 1

    dataset = RLDataset(args.data, tokenizer=tokenizer, shuffle=False)

    if args.compare_dir:
        # Compare multiple checkpoints
        print(f"\nComparing checkpoints in: {args.compare_dir}")
        results = compare_checkpoints(
            args.compare_dir, tokenizer, dataset, args.samples
        )

        print("\n" + "=" * 60)
        print("Checkpoint Comparison")
        print("=" * 60)
        print(f"{'Checkpoint':<15} {'Accuracy':>10} {'Format':>10} {'Length':>10} {'Verify':>10}")
        print("-" * 60)

        for checkpoint, metrics in sorted(results.items(), key=lambda x: str(x[0])):
            print(
                f"{checkpoint:<15} "
                f"{metrics['accuracy']:>9.1%} "
                f"{metrics['format_rate']:>9.1%} "
                f"{metrics['avg_length']:>9.0f} "
                f"{metrics['avg_verification']:>9.2f}"
            )

    else:
        # Assess single checkpoint
        if not os.path.exists(args.checkpoint):
            print(f"Error: Checkpoint not found at {args.checkpoint}")
            return 1

        print(f"\nAssessing: {args.checkpoint}")
        print(f"Data: {args.data}")
        print(f"Samples: {args.samples}")

        model = load_model(args.checkpoint)
        results = assess_model(
            model, tokenizer, dataset,
            num_samples=args.samples,
            temperature=args.temperature,
            verbose=args.verbose,
        )

        print("\n" + "=" * 60)
        print("Assessment Results")
        print("=" * 60)
        print(f"Accuracy: {results['accuracy']:.1%} ({results['correct']}/{results['total']})")
        print(f"Format compliance: {results['format_rate']:.1%}")
        print(f"Average response length: {results['avg_length']:.0f} chars")
        print(f"Average verification patterns: {results['avg_verification']:.2f}")
        print(f"Average reflection patterns: {results['avg_reflection']:.2f}")

        # Show some examples
        if args.verbose:
            print("\n" + "=" * 60)
            print("Example Outputs")
            print("=" * 60)

            # Show correct examples
            correct = [r for r in results["responses"] if r["correct"]][:3]
            if correct:
                print("\n--- Correct Examples ---")
                for ex in correct:
                    print(f"\nQ: {ex['question']}")
                    print(f"A: {ex['expected']}")
                    print(f"Response:\n{ex['response'][:500]}")

            # Show incorrect examples
            incorrect = [r for r in results["responses"] if not r["correct"]][:3]
            if incorrect:
                print("\n--- Incorrect Examples ---")
                for ex in incorrect:
                    print(f"\nQ: {ex['question']}")
                    print(f"Expected: {ex['expected']}")
                    print(f"Response:\n{ex['response'][:500]}")

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nResults saved to: {args.output}")

    print("\n" + "=" * 60)
    print("Assessment Complete!")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
