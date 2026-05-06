"""
GRPO (Group Relative Policy Optimization) for RL training.
Based on DeepSeek-R1 paper.

Supports ablation studies with configurable:
- Reward weights (accuracy vs format)
- KL coefficient
- Number of samples per question
- Temperature
"""

import copy
import json
import math
import os
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.model.gpt import GPT, GPTConfig
from src.data.datasets import RLDataset
from src.data.tokenizer import get_tokenizer, Tokenizer
from src.rewards.math_reward import accuracy_reward, count_verification_patterns
from src.rewards.format_reward import format_reward, combined_format_reward


@dataclass
class GRPOConfig:
    """GRPO RL configuration with ablation support."""
    # Model
    model_path: str = "checkpoints/sft/best.npz"
    ref_model_path: str = "checkpoints/sft/best.npz"

    # GRPO core parameters
    learning_rate: float = 3e-6
    kl_coefficient: float = 0.001
    clip_epsilon: float = 0.2

    # Sampling
    samples_per_question: int = 8  # G in GRPO
    temperature: float = 1.0
    max_response_length: int = 512
    top_k: int = 50

    # Batch settings
    batch_size: int = 16
    gradient_accumulation_steps: int = 2

    # Training
    total_steps: int = 2000
    assess_interval: int = 100
    log_interval: int = 10

    # Reward configuration (for ablations)
    accuracy_weight: float = 1.0
    format_weight: float = 0.1
    length_bonus: bool = False
    length_target: int = 200

    # Data
    data_path: str = "data/rl/train.jsonl"
    val_path: str = "data/rl/val.jsonl"

    # Checkpointing
    checkpoint_dir: str = "checkpoints/rl"
    save_interval: int = 500

    # Reproducibility
    seed: int = 42

    # Ablation settings
    ablation_name: str = "default"
    ablation_params: Dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> "GRPOConfig":
        """Load config from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        flat = {}
        for section in ["rl", "model"]:
            if section in data:
                flat.update(data[section])

        # Map eval_interval to assess_interval
        if "eval_interval" in flat:
            flat["assess_interval"] = flat.pop("eval_interval")

        # Get type hints for explicit conversion
        type_hints = {f.name: f.type for f in fields(cls)}

        converted = {}
        for k, v in flat.items():
            if hasattr(cls, k) and v is not None:
                expected_type = type_hints.get(k)
                if expected_type == float and isinstance(v, str):
                    converted[k] = float(v)
                elif expected_type == int and isinstance(v, str):
                    converted[k] = int(v)
                elif expected_type == bool and isinstance(v, str):
                    converted[k] = v.lower() in ('true', '1', 'yes')
                else:
                    converted[k] = v

        return cls(**converted)

    def with_ablation(self, name: str, **params) -> "GRPOConfig":
        """Create config variant for ablation study."""
        config = copy.copy(self)
        config.ablation_name = name
        config.ablation_params = params

        for key, value in params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        # Update checkpoint dir for ablation
        config.checkpoint_dir = f"{self.checkpoint_dir}_{name}"

        return config


class GRPO:
    """
    Group Relative Policy Optimization trainer.

    Implements the GRPO algorithm from DeepSeek-R1:
    1. Sample G responses per question
    2. Compute rewards for each response
    3. Calculate group-relative advantages
    4. Update policy with clipped objective
    """

    def __init__(
        self,
        model: GPT,
        ref_model: GPT,
        tokenizer: Tokenizer,
        config: GRPOConfig,
    ):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.config = config

        # Optimizer
        self.optimizer = optim.AdamW(
            learning_rate=config.learning_rate,
        )

        # Metrics tracking
        self.metrics_history = []

    def _pad_and_stack(
        self, sequences: List[mx.array], pad_value: int = 0
    ) -> Tuple[mx.array, List[int]]:
        """
        Pad sequences to the same length and stack into a batch.

        Returns:
            padded: Stacked tensor of shape (batch, max_len)
            lengths: List of original sequence lengths
        """
        lengths = [seq.shape[1] for seq in sequences]
        max_len = max(lengths)

        padded = []
        for seq in sequences:
            seq_len = seq.shape[1]
            if seq_len < max_len:
                padding = mx.full((1, max_len - seq_len), pad_value, dtype=seq.dtype)
                padded.append(mx.concatenate([seq, padding], axis=1))
            else:
                padded.append(seq)

        return mx.concatenate(padded, axis=0), lengths

    def compute_rewards(
        self,
        responses: List[str],
        ground_truths: List[str],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute rewards for a batch of responses.

        Args:
            responses: List of generated responses
            ground_truths: List of expected answers

        Returns:
            total_rewards: Array of total reward values
            reward_components: Dict of individual reward components
        """
        accuracy_rewards = np.array([
            accuracy_reward(r, gt) for r, gt in zip(responses, ground_truths)
        ])

        format_rewards = np.array([format_reward(r) for r in responses])

        # Length bonus (optional, for ablations)
        if self.config.length_bonus:
            length_rewards = np.array([
                1.0 if len(r) > self.config.length_target else len(r) / self.config.length_target
                for r in responses
            ])
        else:
            length_rewards = np.zeros(len(responses))

        # Total reward
        total = (
            self.config.accuracy_weight * accuracy_rewards +
            self.config.format_weight * format_rewards +
            0.05 * length_rewards  # Small length bonus if enabled
        )

        return total, {
            "accuracy": accuracy_rewards,
            "format": format_rewards,
            "length": length_rewards,
        }

    def compute_advantages(self, rewards: np.ndarray, G: int) -> np.ndarray:
        """
        Compute group-relative advantages.

        For each question, normalize rewards across the G samples.
        """
        # Reshape to (num_questions, G)
        num_questions = len(rewards) // G
        rewards = rewards.reshape(num_questions, G)

        # Compute advantages: (r - mean) / (std + eps)
        mean = rewards.mean(axis=1, keepdims=True)
        std = rewards.std(axis=1, keepdims=True)
        advantages = (rewards - mean) / (std + 1e-8)

        return advantages.flatten()

    def compute_log_probs(
        self,
        model: GPT,
        input_ids: mx.array,
        response_ids: mx.array,
        prompt_lengths: Optional[List[int]] = None,
        response_lengths: Optional[List[int]] = None,
    ) -> mx.array:
        """
        Compute log probabilities of response tokens.

        Args:
            model: The model to use for computing log probs
            input_ids: Padded prompt token IDs (batch, max_prompt_len)
            response_ids: Padded response token IDs (batch, max_response_len)
            prompt_lengths: Original lengths of each prompt (before padding)
            response_lengths: Original lengths of each response (before padding)
        """
        batch_size = input_ids.shape[0]
        max_prompt_len = input_ids.shape[1]
        max_response_len = response_ids.shape[1]

        # If no lengths provided, assume no padding
        if prompt_lengths is None:
            prompt_lengths = [max_prompt_len] * batch_size
        if response_lengths is None:
            response_lengths = [max_response_len] * batch_size

        # Concatenate prompt and response
        full_ids = mx.concatenate([input_ids, response_ids], axis=1)

        # Get logits
        logits, _ = model(full_ids)

        # Compute log softmax over vocabulary
        log_probs_all = mx.log(mx.softmax(logits, axis=-1) + 1e-10)

        # For each sample, extract log probs for response tokens using its actual prompt length
        sequence_log_probs = []
        for i in range(batch_size):
            p_len = prompt_lengths[i]
            r_len = response_lengths[i]

            # Get log probs for positions [p_len-1 : p_len-1+r_len] (shifted for next-token pred)
            # These predict tokens at positions [p_len : p_len+r_len]
            start_idx = p_len - 1
            end_idx = p_len - 1 + r_len

            # Get response token IDs (unpadded)
            response_tokens = response_ids[i, :r_len]

            # Get log probs at those positions
            position_log_probs = log_probs_all[i, start_idx:end_idx, :]

            # Gather log probs for actual tokens
            token_log_probs = mx.take_along_axis(
                position_log_probs,
                response_tokens[:, None],
                axis=-1
            ).squeeze(-1)

            # Sum log probs for this sequence
            seq_log_prob = mx.sum(token_log_probs)
            sequence_log_probs.append(seq_log_prob)

        return mx.stack(sequence_log_probs)

    def generate_responses(
        self,
        prompts: List[Dict],
        G: int,
    ) -> Tuple[List[str], List[mx.array], List[mx.array]]:
        """
        Generate G responses per prompt.

        Returns:
            responses: List of response strings
            prompt_ids: List of prompt token arrays
            response_ids: List of response token arrays
        """
        all_responses = []
        all_prompt_ids = []
        all_response_ids = []

        for prompt_data in prompts:
            prompt_ids = mx.array([prompt_data["prompt_ids"]])

            for _ in range(G):
                # Generate response
                generated = self.model.generate(
                    prompt_ids,
                    max_new_tokens=self.config.max_response_length,
                    temperature=self.config.temperature,
                    top_k=self.config.top_k,
                    stop_tokens=[self.tokenizer.eos_token_id],
                )

                # Extract response tokens (after prompt)
                prompt_len = prompt_ids.shape[1]
                response_ids = generated[:, prompt_len:]

                # Decode response
                response_text = self.tokenizer.decode(response_ids[0].tolist())

                all_responses.append(response_text)
                all_prompt_ids.append(prompt_ids)
                all_response_ids.append(response_ids)

        return all_responses, all_prompt_ids, all_response_ids

    def grpo_loss(
        self,
        prompt_ids: mx.array,
        response_ids: mx.array,
        advantages: mx.array,
        prompt_lengths: Optional[List[int]] = None,
        response_lengths: Optional[List[int]] = None,
    ) -> Tuple[mx.array, Dict[str, float]]:
        """
        Compute GRPO loss.

        Args:
            prompt_ids: Prompt token IDs (possibly padded)
            response_ids: Response token IDs (possibly padded)
            advantages: Normalized advantages
            prompt_lengths: Original prompt lengths (before padding)
            response_lengths: Original response lengths (before padding)

        Returns:
            loss: Total loss value
            metrics: Dictionary of loss components
        """
        # Compute log probs under current and reference policy
        log_probs = self.compute_log_probs(
            self.model, prompt_ids, response_ids, prompt_lengths, response_lengths
        )
        ref_log_probs = mx.stop_gradient(
            self.compute_log_probs(
                self.ref_model, prompt_ids, response_ids, prompt_lengths, response_lengths
            )
        )

        # Ratio for clipping
        ratio = mx.exp(log_probs - ref_log_probs)

        # Clipped objective
        advantages_mx = mx.array(advantages)
        clipped_ratio = mx.clip(ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon)

        policy_loss = -mx.minimum(
            ratio * advantages_mx,
            clipped_ratio * advantages_mx
        )

        # KL penalty
        kl_div = ref_log_probs - log_probs

        # Total loss
        loss = mx.mean(policy_loss) + self.config.kl_coefficient * mx.mean(kl_div)

        metrics = {
            "policy_loss": mx.mean(policy_loss).item(),
            "kl_div": mx.mean(kl_div).item(),
            "ratio_mean": mx.mean(ratio).item(),
            "ratio_std": mx.std(ratio).item(),
        }

        return loss, metrics

    def train_step(self, batch: List[Dict]) -> Dict[str, float]:
        """
        Execute one GRPO training step.
        """
        G = self.config.samples_per_question

        # Generate G responses per question
        responses, prompt_ids, response_ids = self.generate_responses(batch, G)

        # Get ground truth answers (repeated G times)
        ground_truths = []
        for problem in batch:
            ground_truths.extend([problem["answer"]] * G)

        # Compute rewards
        rewards, reward_components = self.compute_rewards(responses, ground_truths)

        # Compute advantages
        advantages = self.compute_advantages(rewards, G)

        # GRPO update
        total_loss = 0.0
        all_metrics = []

        # Get pad token for padding sequences
        pad_token = self.tokenizer.pad_token_id

        # Process in mini-batches
        for i in range(0, len(prompt_ids), self.config.batch_size):
            end_idx = min(i + self.config.batch_size, len(prompt_ids))

            # Pad and stack batch (handles variable-length sequences)
            batch_prompts, prompt_lengths = self._pad_and_stack(
                prompt_ids[i:end_idx], pad_value=pad_token
            )
            batch_responses, response_lengths = self._pad_and_stack(
                response_ids[i:end_idx], pad_value=pad_token
            )
            batch_advantages = advantages[i:end_idx]

            # Store lengths for use in loss function (capture in closure)
            p_lens = prompt_lengths
            r_lens = response_lengths

            # Compute loss and gradients
            def loss_fn(model):
                return self.grpo_loss(
                    batch_prompts, batch_responses, batch_advantages,
                    prompt_lengths=p_lens, response_lengths=r_lens
                )[0]

            loss, grads = nn.value_and_grad(self.model, loss_fn)(self.model)

            # Update
            self.optimizer.update(self.model, grads)

            total_loss += loss.item()

        # Aggregate metrics
        metrics = {
            "loss": total_loss / len(batch),
            "reward_mean": np.mean(rewards),
            "reward_std": np.std(rewards),
            "accuracy_rate": np.mean(reward_components["accuracy"]),
            "format_rate": np.mean(reward_components["format"]),
            "response_length": np.mean([len(r) for r in responses]),
        }

        # Count emergent behaviors
        verification_counts = [count_verification_patterns(r) for r in responses]
        metrics["verification_count"] = np.mean([c["verification"] for c in verification_counts])
        metrics["reflection_count"] = np.mean([c["reflection"] for c in verification_counts])

        return metrics

    def assess(self, dataset: RLDataset, num_samples: int = 100) -> Dict[str, float]:
        """
        Assess model on validation set.
        """
        all_responses = []
        all_ground_truths = []

        batch = dataset.get_batch(num_samples)

        for problem in batch:
            prompt_ids = mx.array([problem["prompt_ids"]])

            # Generate single response (greedy)
            generated = self.model.generate(
                prompt_ids,
                max_new_tokens=self.config.max_response_length,
                temperature=0.7,  # Slightly lower for assessment
                top_k=50,
            )

            prompt_len = prompt_ids.shape[1]
            response_ids = generated[:, prompt_len:]
            response_text = self.tokenizer.decode(response_ids[0].tolist())

            all_responses.append(response_text)
            all_ground_truths.append(problem["answer"])

        # Compute metrics
        rewards, components = self.compute_rewards(all_responses, all_ground_truths)

        return {
            "assess_reward": np.mean(rewards),
            "assess_accuracy": np.mean(components["accuracy"]),
            "assess_format": np.mean(components["format"]),
            "assess_length": np.mean([len(r) for r in all_responses]),
        }


def _load_model_config(checkpoint_path: str) -> GPTConfig:
    """Load model config from JSON file accompanying checkpoint."""
    base = checkpoint_path.rsplit('.', 1)[0]
    config_path = f"{base}_config.json"
    if os.path.exists(config_path):
        with open(config_path) as f:
            config_dict = json.load(f)
        return GPTConfig(**config_dict)
    else:
        print(f"Warning: No config at {config_path}, using gpt2 defaults")
        return GPTConfig.from_name("gpt2")


def _load_checkpoint_weights(model, checkpoint_path: str):
    """Load weights from checkpoint, handling model. prefix and extra keys."""
    checkpoint = mx.load(checkpoint_path)
    # Filter for model weights and strip prefix
    model_weights = {k[6:]: v for k, v in checkpoint.items() if k.startswith('model.')}
    model.load_weights(list(model_weights.items()))


def train_grpo(config: GRPOConfig):
    """
    Main GRPO training loop.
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
    train_dataset = RLDataset(config.data_path, tokenizer=tokenizer)
    val_dataset = RLDataset(config.val_path, tokenizer=tokenizer, shuffle=False)

    # Load model and reference model
    print(f"Loading model from {config.model_path}...")
    model_config = _load_model_config(config.model_path)
    model = GPT(model_config)
    _load_checkpoint_weights(model, config.model_path)

    # Load reference model (frozen copy)
    ref_model = GPT(model_config)
    _load_checkpoint_weights(ref_model, config.ref_model_path)

    print(f"Model parameters: {model.num_parameters():,}")

    # Create trainer
    trainer = GRPO(model, ref_model, tokenizer, config)

    # Training loop
    print(f"\nStarting GRPO training (ablation: {config.ablation_name})...")
    print(f"Config: accuracy_weight={config.accuracy_weight}, "
          f"format_weight={config.format_weight}, "
          f"kl_coefficient={config.kl_coefficient}")

    best_accuracy = 0.0
    metrics_log = []

    for step in range(1, config.total_steps + 1):
        t0 = time.time()

        # Get batch
        batch = train_dataset.get_batch(config.batch_size // config.samples_per_question)

        # Training step
        metrics = trainer.train_step(batch)
        metrics["step"] = step
        metrics["time"] = time.time() - t0

        metrics_log.append(metrics)

        # Logging
        if step % config.log_interval == 0:
            print(
                f"step {step}: loss={metrics['loss']:.4f}, "
                f"reward={metrics['reward_mean']:.3f}±{metrics['reward_std']:.3f}, "
                f"acc={metrics['accuracy_rate']:.1%}, "
                f"fmt={metrics['format_rate']:.1%}, "
                f"len={metrics['response_length']:.0f}, "
                f"time={metrics['time']:.1f}s"
            )

        # Assessment
        if step % config.assess_interval == 0:
            assess_metrics = trainer.assess(val_dataset)
            print(
                f"  [assess] accuracy={assess_metrics['assess_accuracy']:.1%}, "
                f"format={assess_metrics['assess_format']:.1%}, "
                f"length={assess_metrics['assess_length']:.0f}"
            )

            # Save best model
            if assess_metrics["assess_accuracy"] > best_accuracy:
                best_accuracy = assess_metrics["assess_accuracy"]
                save_path = os.path.join(config.checkpoint_dir, "best.npz")
                flat_params = tree_flatten(model.parameters())
                mx.savez(
                    save_path,
                    **{f"model.{k}": v for k, v in flat_params},
                    step=mx.array(step),
                )
                print(f"  Saved best model (acc={best_accuracy:.1%})")

        # Checkpointing
        if step % config.save_interval == 0:
            save_path = os.path.join(config.checkpoint_dir, f"step_{step}.npz")
            flat_params = tree_flatten(model.parameters())
            mx.savez(
                save_path,
                **{f"model.{k}": v for k, v in flat_params},
                step=mx.array(step),
            )

    # Save metrics log
    import json
    metrics_path = os.path.join(config.checkpoint_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_log, f, indent=2, default=float)

    print(f"\nTraining complete! Best accuracy: {best_accuracy:.1%}")
    print(f"Metrics saved to {metrics_path}")

    return model, metrics_log


def run_ablations(base_config: GRPOConfig):
    """
    Run multiple ablation studies.
    """
    ablations = [
        # Default configuration
        ("default", {}),

        # Accuracy-only (no format reward)
        ("accuracy_only", {"accuracy_weight": 1.0, "format_weight": 0.0}),

        # High format weight
        ("high_format", {"accuracy_weight": 1.0, "format_weight": 0.5}),

        # Low KL (more exploration)
        ("low_kl", {"kl_coefficient": 0.0001}),

        # High KL (stay close to SFT)
        ("high_kl", {"kl_coefficient": 0.01}),

        # More samples per question
        ("more_samples", {"samples_per_question": 16}),

        # Higher temperature (more exploration)
        ("high_temp", {"temperature": 1.2}),

        # Lower temperature (more exploitation)
        ("low_temp", {"temperature": 0.7}),
    ]

    results = {}

    for name, params in ablations:
        print(f"\n{'='*60}")
        print(f"Running ablation: {name}")
        print(f"Parameters: {params}")
        print(f"{'='*60}\n")

        config = base_config.with_ablation(name, **params)

        try:
            _, metrics = train_grpo(config)
            final_acc = metrics[-1].get("accuracy_rate", 0)
            results[name] = {
                "params": params,
                "final_accuracy": final_acc,
                "metrics_file": os.path.join(config.checkpoint_dir, "metrics.json"),
            }
        except Exception as e:
            print(f"Ablation {name} failed: {e}")
            results[name] = {"error": str(e)}

    # Print summary
    print(f"\n{'='*60}")
    print("Ablation Study Summary")
    print(f"{'='*60}")
    for name, result in results.items():
        if "error" in result:
            print(f"{name}: FAILED - {result['error']}")
        else:
            print(f"{name}: accuracy={result['final_accuracy']:.1%}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GRPO RL Training")
    parser.add_argument("--config", type=str, default="configs/gpt2_124m.yaml")
    parser.add_argument("--ablations", action="store_true", help="Run ablation studies")
    parser.add_argument("--ablation", type=str, default=None, help="Run specific ablation")
    args = parser.parse_args()

    # Load config
    if os.path.exists(args.config):
        config = GRPOConfig.from_yaml(args.config)
    else:
        print(f"Config file not found, using defaults")
        config = GRPOConfig()

    if args.ablations:
        # Run all ablations
        run_ablations(config)
    elif args.ablation:
        # Run specific ablation
        ablation_configs = {
            "accuracy_only": {"accuracy_weight": 1.0, "format_weight": 0.0},
            "high_format": {"accuracy_weight": 1.0, "format_weight": 0.5},
            "low_kl": {"kl_coefficient": 0.0001},
            "high_kl": {"kl_coefficient": 0.01},
        }
        if args.ablation in ablation_configs:
            config = config.with_ablation(args.ablation, **ablation_configs[args.ablation])
        train_grpo(config)
    else:
        # Run default training
        train_grpo(config)
