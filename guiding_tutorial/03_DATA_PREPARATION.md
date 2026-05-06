# Tutorial 03: Data Preparation

## What You'll Learn

In this tutorial, you will learn how to:

- Understand the custom tokenizer with chain-of-thought special tokens
- Work with the three dataset classes: PretrainDataset, SFTDataset, and RLDataset
- Prepare training data for each phase of the pipeline
- Verify your data is correctly formatted and ready for training

## Prerequisites

- Completed [01_OVERVIEW.md](01_OVERVIEW.md) - Understanding the pipeline
- Completed [02_SETUP.md](02_SETUP.md) - Environment installed and working
- Python environment activated with all dependencies

## Estimated Time

~30 minutes

---

## 1. The Tokenizer

The tokenizer is the bridge between human-readable text and the numerical token IDs that the model processes. Our implementation wraps the GPT-2 tokenizer from `tiktoken` and adds special tokens for chain-of-thought reasoning.

### Location

```
src/data/tokenizer.py
```

### Special Tokens for Chain-of-Thought

The tokenizer defines 7 special tokens that enable structured reasoning:

```python
SPECIAL_TOKENS = {
    "<|user|>": 50258,       # Marks start of user message
    "<|assistant|>": 50259,  # Marks start of assistant response
    "<think>": 50260,        # Opens thinking/reasoning section
    "</think>": 50261,       # Closes thinking/reasoning section
    "<answer>": 50262,       # Opens final answer section
    "</answer>": 50263,      # Closes final answer section
    "<|endoftext|>": 50256,  # End of sequence marker
}
```

### Vocabulary Size

- **Base GPT-2 vocabulary**: 50,257 tokens
- **With special tokens**: 50,264 tokens (50,257 + 7)

### Key Methods

The `Tokenizer` class provides these essential methods:

```python
# Initialize tokenizer
from src.data.tokenizer import Tokenizer, get_tokenizer

tokenizer = get_tokenizer()  # Convenience function

# Encode text to token IDs
tokens = tokenizer.encode("Hello, world!")
# Returns: [15496, 11, 995, 0]

# Decode token IDs back to text
text = tokenizer.decode([15496, 11, 995, 0])
# Returns: "Hello, world!"
```

### Encoding with Special Tokens

The `encode()` method intelligently handles special tokens by finding them in the text and replacing them with their token IDs:

```python
cot_text = "<|user|>\nWhat is 2+2?\n<|assistant|>\n<think>\nLet me add 2 and 2.\n</think>\n<answer>4</answer>"
tokens = tokenizer.encode(cot_text)
```

This produces a token sequence where special tokens like `<think>` become single token IDs (e.g., 50260) rather than being split into multiple subword tokens.

---

## 2. Dataset Classes

Three dataset classes handle data loading for each training phase:

### 2.1 PretrainDataset

**Purpose**: Load tokenized text for language model pre-training.

**Location**: `src/data/datasets.py`

**Key Features**:
- Loads data from binary `.bin` files using `np.memmap` for memory efficiency
- Returns (x, y) pairs where y is x shifted by one token
- Supports random batch sampling

```python
class PretrainDataset:
    def __init__(
        self,
        data_path: str,           # Path to .bin file
        block_size: int = 512,    # Sequence length
        tokenizer: Optional[Tokenizer] = None,
    ):
        # Load memory-mapped data
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')

    def get_batch(self, batch_size: int) -> Tuple[mx.array, mx.array]:
        # Random starting positions
        ix = np.random.randint(0, len(self), size=(batch_size,))

        # Extract sequences
        x = np.stack([self.data[i:i + self.block_size] for i in ix])
        y = np.stack([self.data[i + 1:i + 1 + self.block_size] for i in ix])

        return mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32))
```

### 2.2 SFTDataset

**Purpose**: Load supervised fine-tuning examples with chain-of-thought formatting.

**Input Format**: JSONL file with `{"prompt", "response"}` entries

**Key Features**:
- Formats examples as: `<|user|>\n{prompt}\n<|assistant|>\n{response}`
- Handles padding and truncation
- Supports batch iteration

```python
class SFTDataset:
    def _process_example(self, example: Dict) -> Dict:
        # Format as conversation
        text = f"<|user|>\n{example['prompt']}\n<|assistant|>\n{example['response']}"

        # Tokenize
        tokens = self.tokenizer.encode(text, max_length=self.max_seq_length, truncation=True)

        return {
            "input_ids": tokens,
            "labels": tokens.copy(),  # Same as input for language modeling
            "text": text,
        }
```

### 2.3 RLDataset

**Purpose**: Load math problems for reinforcement learning training.

**Input Format**: JSONL file with `{"question", "answer"}` entries

**Key Features**:
- Formats prompt only (model generates response during RL)
- Stores ground truth answer for reward computation

```python
class RLDataset:
    def _process_problem(self, problem: Dict) -> Dict:
        # Format as prompt (model will complete)
        prompt = f"<|user|>\n{problem['question']}\n<|assistant|>\n"

        prompt_ids = self.tokenizer.encode(prompt, max_length=self.max_prompt_length, truncation=True)

        return {
            "prompt_ids": prompt_ids,
            "prompt": prompt,
            "question": problem["question"],
            "answer": problem["answer"],  # Ground truth for reward
        }
```

---

## 3. Running the Data Preparation Script

The script `scripts/01_prepare_data.py` handles all data preparation tasks.

### Command Line Options

```bash
# Prepare all data (recommended for first run)
python scripts/01_prepare_data.py --task all

# Prepare specific phases
python scripts/01_prepare_data.py --task pretrain  # Pre-training data only
python scripts/01_prepare_data.py --task sft       # SFT data only
python scripts/01_prepare_data.py --task rl        # RL data only

# Quick test with small datasets
python scripts/01_prepare_data.py --task all --small
```

### What Each Task Does

#### `--task pretrain`

1. Downloads OpenWebText from Hugging Face (configurable sample count)
2. Tokenizes all text using the GPT-2 tokenizer
3. Concatenates tokens with `<|endoftext|>` between documents
4. Splits into train (90%) and validation (10%)
5. Saves as binary files: `data/pretrain/train.bin` and `data/pretrain/val.bin`

**Default**: 100,000 samples (use `--pretrain-samples` to adjust)

**Expected Output**:
```
Loading OpenWebText dataset (100000 samples)...
Tokenizing...
Total tokens: ~50,000,000
Saved 45,000,000 train tokens to data/pretrain/train.bin
Saved 5,000,000 val tokens to data/pretrain/val.bin
```

#### `--task sft`

1. Downloads GSM8K (math word problems) from Hugging Face
2. Extracts reasoning steps and final answer
3. Formats responses with CoT tags: `<think>...\n</think>\n<answer>...</answer>`
4. Saves as JSONL: `data/sft/train.jsonl` and `data/sft/val.jsonl`

**Default**: 1,000 examples (use `--sft-samples` to adjust)

**Expected Output**:
```
Loading GSM8K dataset...
Saved 900 train examples to data/sft/train.jsonl
Saved 100 val examples to data/sft/val.jsonl
```

#### `--task rl`

1. Downloads full GSM8K train and test splits
2. Extracts question and numeric answer (after `####`)
3. Saves as JSONL: `data/rl/train.jsonl` and `data/rl/val.jsonl`

**Expected Output**:
```
Loading GSM8K dataset...
Saved 7473 train examples to data/rl/train.jsonl
Saved 1319 val examples to data/rl/val.jsonl
```

---

## 4. Verification

After running data preparation, verify your data is ready:

### Check Pre-training Data

```bash
# Verify files exist
ls -lh data/pretrain/

# Expected output:
# -rw-r--r--  train.bin  (~100-200 MB)
# -rw-r--r--  val.bin    (~10-20 MB)
```

You can also verify the binary data loads correctly:

```python
import numpy as np

data = np.memmap("data/pretrain/train.bin", dtype=np.uint16, mode='r')
print(f"Total tokens: {len(data):,}")
print(f"First 10 tokens: {data[:10]}")
```

### Check SFT Data

```bash
# View first example
head -n 1 data/sft/train.jsonl | python -m json.tool
```

**Expected format**:
```json
{
    "prompt": "Janet's ducks lay 16 eggs per day...",
    "response": "<think>\nJanet's ducks lay 16 eggs per day...\n</think>\n<answer>18</answer>",
    "answer": "18"
}
```

### Check RL Data

```bash
# View first example
head -n 1 data/rl/train.jsonl | python -m json.tool
```

**Expected format**:
```json
{
    "question": "Janet's ducks lay 16 eggs per day...",
    "answer": "18"
}
```

---

## 5. Troubleshooting

### "ModuleNotFoundError: No module named 'datasets'"

Install the Hugging Face datasets library:
```bash
pip install datasets
```

### "Connection error" or "Rate limit exceeded"

Hugging Face may have connection issues. Try:
```bash
# Set HF hub to use cache aggressively
export HF_DATASETS_OFFLINE=1  # Use cached data if available

# Or retry after waiting
sleep 60 && python scripts/01_prepare_data.py --task all
```

### "Out of memory" during tokenization

For large datasets, reduce sample count:
```bash
python scripts/01_prepare_data.py --task pretrain --pretrain-samples 50000
```

### Binary file appears corrupted

Delete and regenerate:
```bash
rm -rf data/pretrain/
python scripts/01_prepare_data.py --task pretrain
```

### JSONL parsing errors

Check for malformed JSON:
```bash
python -c "import json; [json.loads(l) for l in open('data/sft/train.jsonl')]"
```

---

## 6. Checkpoint Questions

Before proceeding to pre-training, ensure you can answer:

1. **What are the 7 special tokens and why are they needed?**
   - Answer: `<|user|>`, `<|assistant|>`, `<think>`, `</think>`, `<answer>`, `</answer>`, `<|endoftext|>` - they structure conversations and enable chain-of-thought reasoning

2. **What is the vocabulary size with special tokens?**
   - Answer: 50,264 (50,257 base + 7 special tokens)

3. **Why does PretrainDataset use np.memmap?**
   - Answer: Memory efficiency - loads data from disk on demand rather than loading entire dataset into RAM

4. **What format does SFTDataset expect for each example?**
   - Answer: JSONL with `{"prompt": "...", "response": "..."}` where response includes CoT tags

5. **How does RLDataset differ from SFTDataset?**
   - Answer: RLDataset only formats the prompt; the model generates the response during RL training. It stores the ground truth answer for reward computation.

---

## Next Steps

With your data prepared, you're ready to train your first language model from scratch.

Continue to [04_PRETRAINING.md](04_PRETRAINING.md) to learn about the pre-training process.
