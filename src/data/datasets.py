"""
Data loading utilities for pre-training, SFT, and RL.
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .tokenizer import Tokenizer, get_tokenizer


class PretrainDataset:
    """
    Dataset for pre-training on text data.
    Stores tokenized data in memory-mapped binary files.
    """

    def __init__(
        self,
        data_path: str,
        block_size: int = 512,
        tokenizer: Optional[Tokenizer] = None,
    ):
        """
        Initialize pre-training dataset.

        Args:
            data_path: Path to binary data file (.bin)
            block_size: Sequence length for training
            tokenizer: Tokenizer instance (for vocab_size)
        """
        self.block_size = block_size
        self.tokenizer = tokenizer or get_tokenizer()

        # Load memory-mapped data
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
        self.num_tokens = len(self.data)

        print(f"Loaded {self.num_tokens:,} tokens from {data_path}")

    def __len__(self) -> int:
        """Return number of possible sequences."""
        return max(0, self.num_tokens - self.block_size)

    def get_batch(self, batch_size: int) -> Tuple[mx.array, mx.array]:
        """
        Get a random batch of sequences.

        Args:
            batch_size: Number of sequences

        Returns:
            x: Input sequences (B, T)
            y: Target sequences (B, T)
        """
        # Random starting positions
        ix = np.random.randint(0, len(self), size=(batch_size,))

        # Extract sequences
        x = np.stack([self.data[i:i + self.block_size] for i in ix])
        y = np.stack([self.data[i + 1:i + 1 + self.block_size] for i in ix])

        return mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32))


class SFTDataset:
    """
    Dataset for supervised fine-tuning with chain-of-thought examples.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Optional[Tokenizer] = None,
        max_seq_length: int = 1024,
        shuffle: bool = True,
    ):
        """
        Initialize SFT dataset.

        Args:
            data_path: Path to JSONL file with examples
            tokenizer: Tokenizer instance
            max_seq_length: Maximum sequence length
            shuffle: Whether to shuffle data
        """
        self.tokenizer = tokenizer or get_tokenizer()
        self.max_seq_length = max_seq_length
        self.shuffle = shuffle

        # Load examples
        self.examples = []
        with open(data_path, 'r') as f:
            for line in f:
                example = json.loads(line)
                self.examples.append(example)

        print(f"Loaded {len(self.examples)} SFT examples from {data_path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        """Get a single example."""
        example = self.examples[idx]
        return self._process_example(example)

    def _process_example(self, example: Dict) -> Dict:
        """
        Process a single example into model inputs.

        Expected format:
        {
            "prompt": "What is 2+2?",
            "response": "<think>Let me add...</think>\n<answer>4</answer>"
        }
        """
        # Format as conversation
        text = f"<|user|>\n{example['prompt']}\n<|assistant|>\n{example['response']}"

        # Tokenize
        tokens = self.tokenizer.encode(text, max_length=self.max_seq_length, truncation=True)

        # Create labels (same as input for language modeling)
        # In practice, we might mask the prompt part
        input_ids = tokens
        labels = tokens.copy()

        return {
            "input_ids": input_ids,
            "labels": labels,
            "text": text,
        }

    def get_batch(self, batch_size: int) -> Tuple[mx.array, mx.array]:
        """Get a random batch."""
        indices = random.sample(range(len(self)), min(batch_size, len(self)))

        examples = [self._process_example(self.examples[i]) for i in indices]

        # Pad to same length
        max_len = max(len(ex["input_ids"]) for ex in examples)

        input_ids = []
        labels = []

        for ex in examples:
            pad_len = max_len - len(ex["input_ids"])
            input_ids.append(ex["input_ids"] + [self.tokenizer.pad_token_id] * pad_len)
            # Use -100 for padding in labels (ignored in loss)
            labels.append(ex["labels"] + [-100] * pad_len)

        return mx.array(input_ids), mx.array(labels)

    def iterate(self, batch_size: int) -> Iterator[Tuple[mx.array, mx.array]]:
        """Iterate over dataset in batches."""
        indices = list(range(len(self)))
        if self.shuffle:
            random.shuffle(indices)

        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            examples = [self._process_example(self.examples[j]) for j in batch_indices]

            max_len = max(len(ex["input_ids"]) for ex in examples)

            input_ids = []
            labels = []

            for ex in examples:
                pad_len = max_len - len(ex["input_ids"])
                input_ids.append(ex["input_ids"] + [self.tokenizer.pad_token_id] * pad_len)
                labels.append(ex["labels"] + [-100] * pad_len)

            yield mx.array(input_ids), mx.array(labels)


class RLDataset:
    """
    Dataset for RL training with math problems.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Optional[Tokenizer] = None,
        max_prompt_length: int = 256,
        shuffle: bool = True,
    ):
        """
        Initialize RL dataset.

        Args:
            data_path: Path to JSONL file with problems
            tokenizer: Tokenizer instance
            max_prompt_length: Maximum prompt length
            shuffle: Whether to shuffle data
        """
        self.tokenizer = tokenizer or get_tokenizer()
        self.max_prompt_length = max_prompt_length
        self.shuffle = shuffle

        # Load problems
        self.problems = []
        with open(data_path, 'r') as f:
            for line in f:
                problem = json.loads(line)
                self.problems.append(problem)

        print(f"Loaded {len(self.problems)} RL problems from {data_path}")

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, idx: int) -> Dict:
        """Get a single problem."""
        problem = self.problems[idx]
        return self._process_problem(problem)

    def _process_problem(self, problem: Dict) -> Dict:
        """
        Process a problem into prompt format.

        Expected format:
        {
            "question": "What is 23 + 45?",
            "answer": "68"
        }
        """
        # Format as prompt
        prompt = f"<|user|>\n{problem['question']}\n<|assistant|>\n"

        # Tokenize prompt
        prompt_ids = self.tokenizer.encode(
            prompt,
            max_length=self.max_prompt_length,
            truncation=True
        )

        return {
            "prompt_ids": prompt_ids,
            "prompt": prompt,
            "question": problem["question"],
            "answer": problem["answer"],
        }

    def get_batch(self, batch_size: int) -> List[Dict]:
        """Get a random batch of problems."""
        indices = random.sample(range(len(self)), min(batch_size, len(self)))
        return [self._process_problem(self.problems[i]) for i in indices]

    def iterate(self, batch_size: int) -> Iterator[List[Dict]]:
        """Iterate over dataset in batches."""
        indices = list(range(len(self)))
        if self.shuffle:
            random.shuffle(indices)

        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            yield [self._process_problem(self.problems[j]) for j in batch_indices]


def prepare_pretrain_data(
    output_dir: str,
    num_samples: int = 100000,
    val_split: float = 0.1,
    block_size: int = 512,
) -> None:
    """
    Download and prepare pre-training data from OpenWebText.

    Args:
        output_dir: Directory to save processed data
        num_samples: Number of samples to use
        val_split: Fraction for validation
        block_size: Not used here but kept for API consistency
    """
    from datasets import load_dataset

    print(f"Loading OpenWebText dataset ({num_samples} samples)...")
    dataset = load_dataset("openwebtext", split=f"train[:{num_samples}]")

    # Initialize tokenizer
    tokenizer = get_tokenizer(add_special_tokens=False)

    # Tokenize all texts
    print("Tokenizing...")
    all_tokens = []
    for example in dataset:
        tokens = tokenizer.encode(example["text"])
        all_tokens.extend(tokens)
        all_tokens.append(tokenizer.eos_token_id)  # Add EOS between documents

    all_tokens = np.array(all_tokens, dtype=np.uint16)
    print(f"Total tokens: {len(all_tokens):,}")

    # Split into train/val
    n_val = int(len(all_tokens) * val_split)
    train_tokens = all_tokens[:-n_val]
    val_tokens = all_tokens[-n_val:]

    # Save to binary files
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.bin")
    val_path = os.path.join(output_dir, "val.bin")

    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    print(f"Saved {len(train_tokens):,} train tokens to {train_path}")
    print(f"Saved {len(val_tokens):,} val tokens to {val_path}")


def prepare_sft_data(
    output_dir: str,
    num_examples: int = 1000,
    val_split: float = 0.1,
) -> None:
    """
    Prepare SFT data from GSM8K with chain-of-thought format.

    Args:
        output_dir: Directory to save processed data
        num_examples: Number of examples to use
        val_split: Fraction for validation
    """
    from datasets import load_dataset

    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="train")

    # Process examples
    examples = []
    for item in dataset:
        if len(examples) >= num_examples:
            break

        question = item["question"]
        answer_text = item["answer"]

        # Extract numeric answer (after ####)
        if "####" in answer_text:
            reasoning, final_answer = answer_text.split("####")
            final_answer = final_answer.strip().replace(",", "")
        else:
            reasoning = answer_text
            final_answer = "unknown"

        # Format with CoT tags
        response = f"<think>\n{reasoning.strip()}\n</think>\n<answer>{final_answer}</answer>"

        examples.append({
            "prompt": question,
            "response": response,
            "answer": final_answer,
        })

    # Shuffle and split
    random.shuffle(examples)
    n_val = int(len(examples) * val_split)
    train_examples = examples[:-n_val]
    val_examples = examples[-n_val:]

    # Save to JSONL
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.jsonl")
    val_path = os.path.join(output_dir, "val.jsonl")

    with open(train_path, 'w') as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")

    with open(val_path, 'w') as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Saved {len(train_examples)} train examples to {train_path}")
    print(f"Saved {len(val_examples)} val examples to {val_path}")


def prepare_rl_data(
    output_dir: str,
    val_split: float = 0.1,
) -> None:
    """
    Prepare RL data from GSM8K.

    Args:
        output_dir: Directory to save processed data
        val_split: Fraction for validation
    """
    from datasets import load_dataset

    print("Loading GSM8K dataset...")
    train_data = load_dataset("gsm8k", "main", split="train")
    test_data = load_dataset("gsm8k", "main", split="test")

    def process_split(data, output_path):
        examples = []
        for item in data:
            question = item["question"]
            answer_text = item["answer"]

            # Extract numeric answer
            if "####" in answer_text:
                final_answer = answer_text.split("####")[1].strip().replace(",", "")
            else:
                continue  # Skip malformed examples

            examples.append({
                "question": question,
                "answer": final_answer,
            })

        with open(output_path, 'w') as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")

        return len(examples)

    os.makedirs(output_dir, exist_ok=True)

    # Process train split
    train_path = os.path.join(output_dir, "train.jsonl")
    n_train = process_split(train_data, train_path)
    print(f"Saved {n_train} train examples to {train_path}")

    # Process test split (for evaluation)
    val_path = os.path.join(output_dir, "val.jsonl")
    n_val = process_split(test_data, val_path)
    print(f"Saved {n_val} val examples to {val_path}")


if __name__ == "__main__":
    # Test data preparation
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["pretrain", "sft", "rl", "all"], default="all")
    args = parser.parse_args()

    if args.task in ["pretrain", "all"]:
        prepare_pretrain_data("data/pretrain", num_samples=1000)  # Small test

    if args.task in ["sft", "all"]:
        prepare_sft_data("data/sft", num_examples=100)  # Small test

    if args.task in ["rl", "all"]:
        prepare_rl_data("data/rl")
