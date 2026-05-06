# 05: Supervised Fine-Tuning (SFT)

## What You'll Learn

In this guide, you will:
- Understand why we fine-tune a pre-trained GPT-2 model rather than using our small model
- Learn the `<think>`/`</think>` and `<answer>`/`</answer>` reasoning format
- Walk through the SFT training code in `src/training/sft.py`
- Run SFT training using the provided script
- Evaluate format compliance in generated samples
- Prepare a model ready for GRPO reinforcement learning

## Prerequisites

Complete the following guides before starting:
- [01_SETUP.md](01_SETUP.md) - Environment setup
- [02_MODEL.md](02_MODEL.md) - Understanding the model architecture
- [03_DATA.md](03_DATA.md) - Data preparation
- [04_PRETRAIN.md](04_PRETRAIN.md) - Pretraining (conceptual understanding)

## Estimated Time

- **Understanding**: ~30 minutes
- **Training**: 2-3 hours (M4 Max)
- **Total**: 2.5-3.5 hours

---

## 1. Why Fine-Tune GPT-2 Instead of Our Small Model?

### Leveraging Pre-training

Our 50M model from pretraining learned basic language patterns, but it lacks the depth of knowledge and capability needed for math reasoning. GPT-2 124M offers:

| Aspect | 50M Model (Scratch) | GPT-2 124M (Pre-trained) |
|--------|---------------------|--------------------------|
| **Parameters** | 50 million | 124 million |
| **Training Data** | ~100K samples | WebText (~8M documents) |
| **Language Knowledge** | Basic patterns | Rich vocabulary, grammar |
| **World Knowledge** | Minimal | Significant |
| **Reasoning Capability** | Very limited | Moderate |

### The Key Insight

Pre-training is expensive. By starting from GPT-2's weights (loaded from HuggingFace), we get a model that already "knows English" and has seen mathematical text. We only need to teach it:
1. The specific reasoning format
2. How to structure chain-of-thought responses

This is **much easier** than teaching language and reasoning simultaneously.

---

## 2. The Reasoning Format

### Structure

Every response follows this template:

```
<think>
[Step-by-step reasoning goes here]
[Model shows its work]
[Can include multiple steps, verification]
</think>
<answer>[Final answer here]</answer>
```

### Example

**Prompt**: What is 23 + 45?

**Response**:
```
<think>
I need to add 23 and 45.
Breaking this down:
- 20 + 40 = 60
- 3 + 5 = 8
- 60 + 8 = 68
</think>
<answer>68</answer>
```

### Why This Format?

1. **Explicit Reasoning**: The `<think>` tags create a visible "scratchpad" where the model shows its work
2. **Extractable Answers**: The `<answer>` tags make verification easy for RL rewards
3. **Separable Components**: You can analyze thinking quality vs. answer correctness independently
4. **DeepSeek-R1 Proven**: This format enabled emergent reasoning in their research

---

## 3. Configuration

### configs/gpt2_124m.yaml - SFT Section

The SFT configuration is defined in the config file:

```yaml
sft:
  # Batch settings
  batch_size: 8
  gradient_accumulation_steps: 4
  effective_batch_size: 32

  # Learning rate (lower for fine-tuning)
  learning_rate: 1e-5
  min_learning_rate: 1e-6
  warmup_ratio: 0.1

  # Training duration
  num_epochs: 3
  eval_interval: 100
  log_interval: 10

  # Optimization
  weight_decay: 0.01
  beta1: 0.9
  beta2: 0.999
  grad_clip: 1.0

  # Data
  max_seq_length: 1024
  data_path: "data/sft/train.jsonl"
  val_path: "data/sft/val.jsonl"

  # Checkpointing
  checkpoint_dir: "checkpoints/sft"
```

### Key Hyperparameters Explained

| Parameter | Value | Why |
|-----------|-------|-----|
| `learning_rate` | 1e-5 | Low LR preserves pre-trained knowledge |
| `num_epochs` | 3 | Few epochs prevent overfitting to format |
| `batch_size` | 8 | Balances memory and gradient stability |
| `warmup_ratio` | 0.1 | Prevents early instability |
| `grad_clip` | 1.0 | Prevents exploding gradients |

---

## 4. Code Walkthrough: src/training/sft.py

### 4.1 SFTConfig Dataclass

The configuration is loaded and validated through a dataclass:

```python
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
    # ... more fields
```

### 4.2 Loading Pre-trained GPT-2

The `load_pretrained_gpt2()` function fetches weights from HuggingFace:

```python
# In train() function
if resume_from:
    # Resume from SFT checkpoint
    checkpoint = mx.load(resume_from)
    model_config = GPTConfig(**checkpoint["config"])
    model = GPT(model_config)
    model.load_weights(resume_from)
else:
    # Load from HuggingFace
    model, _ = load_pretrained_gpt2(config.pretrained)
```

This loads the official GPT-2 weights and converts them to MLX format. The model immediately has:
- Pre-trained token embeddings
- Pre-trained attention and FFN weights
- All the language knowledge from WebText training

### 4.3 SFTDataset Integration

The training uses `SFTDataset` from `src/data/datasets.py`:

```python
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
```

The dataset:
- Loads JSONL files containing (question, reasoning, answer) tuples
- Formats them with the `<think>`/`<answer>` tags
- Tokenizes and pads to `max_seq_length`
- Creates labels with `-100` for tokens we don't want to train on (prompts)

### 4.4 Loss Computation with Masking

The `compute_loss_with_mask()` function is crucial - it only computes loss on the response tokens:

```python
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
```

**Key Details**:
1. **Shift by 1**: For next-token prediction, logits at position `i` predict token at position `i+1`
2. **Mask padding**: Labels of `-100` are ignored (prompt tokens and padding)
3. **Weighted average**: Only count non-masked positions in the loss

This means the model learns to **generate responses**, not to echo questions.

### 4.5 Learning Rate Schedule

The training uses warmup + cosine decay:

```python
def get_lr(step: int) -> float:
    if step < warmup_steps:
        return config.learning_rate * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return config.min_learning_rate + (config.learning_rate - config.min_learning_rate) * (
        0.5 * (1 + math.cos(math.pi * progress))
    )
```

**Why This Schedule**:
- **Warmup**: Gradients are noisy early on; small steps prevent instability
- **Cosine decay**: Smooth reduction allows fine-grained adjustments late in training

### 4.6 Training Loop

The epoch-based training loop:

```python
for epoch in range(start_epoch, config.num_epochs):
    for batch_idx, (input_ids, labels) in enumerate(train_dataset.iterate(config.batch_size)):
        # Update learning rate
        lr = get_lr(global_step)
        optimizer.learning_rate = lr

        # Forward and backward
        loss, grads = loss_and_grad_fn(model, input_ids, labels)

        # Gradient clipping
        grad_norm = sum(mx.sum(g ** 2).item() for g in grads.values()) ** 0.5
        if config.grad_clip > 0 and grad_norm > config.grad_clip:
            clip_coef = config.grad_clip / (grad_norm + 1e-6)
            grads = {k: v * clip_coef for k, v in grads.items()}

        # Update
        optimizer.update(model, grads)
```

### 4.7 Sample Generation

The `generate_samples()` function tests the model with formatted prompts:

```python
def generate_samples(
    model: GPT,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> List[str]:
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
```

At the end of training, sample outputs are generated to verify format compliance.

---

## 5. Running SFT Training

### Step 1: Prepare Data

If you haven't already:

```bash
python scripts/01_prepare_data.py --task sft --sft-samples 1000
```

This creates:
- `data/sft/train.jsonl` - Training examples
- `data/sft/val.jsonl` - Validation examples

### Step 2: Run Training

```bash
python scripts/03_train_sft.py
```

Or with a custom config:

```bash
python scripts/03_train_sft.py --config configs/gpt2_124m.yaml
```

### Step 3: Monitor Progress

You'll see output like:

```
Loading data...
Loading pre-trained gpt2...
Model parameters: 124,439,808
Steps per epoch: 125
Total steps: 375
Warmup steps: 37

Starting SFT training...

Epoch 1/3
  step 10: loss 2.8432, avg_loss 3.1245, lr 2.70e-06, samples/sec 45.2
  step 20: loss 2.5123, avg_loss 2.7891, lr 5.41e-06, samples/sec 44.8
  ...
  [assess] step 100: val_loss 2.3456, perplexity 10.43
  Saved best model to checkpoints/sft/best.npz
```

---

## 6. Expected Outputs

### Training Behavior

| Metric | Start | End | Notes |
|--------|-------|-----|-------|
| Loss | ~3.5 | ~2.0 | Depends on data quality |
| Perplexity | ~30 | ~8 | Lower is better |
| Samples/sec | ~40-50 | ~40-50 | Consistent throughout |

### Sample Generations

At the end of training, you'll see generated samples:

```
==================================================
Generating sample outputs...

Prompt: What is 23 + 45?
Response: <|user|>
What is 23 + 45?
<|assistant|>
<think>
I need to add 23 and 45 together.
23 + 45 = 68
</think>
<answer>68</answer>

Prompt: If I have 5 apples and give away 2, how many do I have?
Response: <|user|>
If I have 5 apples and give away 2, how many do I have?
<|assistant|>
<think>
Starting with 5 apples.
Giving away 2 apples.
5 - 2 = 3 apples remaining.
</think>
<answer>3</answer>
```

### Format Compliance

Look for:
- Opening `<think>` tag present
- Closing `</think>` tag present
- Opening `<answer>` tag present
- Closing `</answer>` tag present
- Reasoning appears between think tags
- Final answer appears between answer tags

---

## 7. Success Criteria

### Minimum Success

1. **Training completes** without errors
2. **Loss decreases** from ~3.5 to ~2.0-2.5
3. **Format tags appear** in generated outputs
4. **Structure is correct**: think, then answer

### Good Success

1. **Consistent format**: >90% of samples have all tags
2. **Reasoning attempts**: Model shows work (even if wrong)
3. **Clean answers**: Numeric answers appear in answer tags

### Note on Accuracy

**Accuracy may be low after SFT** - this is expected and acceptable. The goal of SFT is:
- Establish the reasoning format
- Teach the model *how* to structure responses
- NOT to achieve high accuracy (that's RL's job)

---

## 8. Troubleshooting

### Out of Memory (OOM)

**Symptoms**: Training crashes with memory error

**Solutions**:
1. Reduce `batch_size` in config (try 4 or 2)
2. Reduce `max_seq_length` (try 512)
3. Enable gradient checkpointing (if implemented)

### Slow Training

**Symptoms**: Samples/sec much lower than expected

**Solutions**:
1. Ensure MLX is using GPU (`mlx.core.default_device()` should show GPU)
2. Close other memory-intensive applications
3. Check for thermal throttling (monitor with Activity Monitor)

### Format Not Learned

**Symptoms**: Model doesn't produce `<think>`/`<answer>` tags

**Solutions**:
1. Check SFT data format in `data/sft/train.jsonl`
2. Ensure data contains examples with proper tags
3. Train for more epochs (try 5 instead of 3)
4. Increase learning rate slightly (try 2e-5)

### Loss Not Decreasing

**Symptoms**: Loss stays flat or increases

**Solutions**:
1. Check learning rate (might be too low or too high)
2. Verify data is being loaded correctly
3. Check for NaN values in gradients (gradient clipping issue)

---

## 9. Checkpoint Questions

Before moving to GRPO, verify your understanding:

1. **Why do we use a lower learning rate for fine-tuning than pre-training?**
   <details>
   <summary>Answer</summary>
   To preserve the knowledge learned during pre-training. Large updates could "forget" useful patterns.
   </details>

2. **What is the purpose of the -100 label in loss computation?**
   <details>
   <summary>Answer</summary>
   Tokens with label -100 are ignored in loss computation. This is used for prompt tokens and padding - we only want to train the model on generating responses.
   </details>

3. **Why do we "shift" logits and labels?**
   <details>
   <summary>Answer</summary>
   For next-token prediction. The logits at position i predict what token should come at position i+1.
   </details>

4. **What happens if you remove the format reward during RL?**
   <details>
   <summary>Answer</summary>
   The model may lose the reasoning format, potentially outputting answers directly without thinking steps (shortcutting).
   </details>

---

## 10. Next Steps

Your SFT model is now ready for reinforcement learning. The model:
- Knows the reasoning format
- Attempts to show its work
- Produces extractable answers

Continue to **[06_GRPO_RL.md](06_GRPO_RL.md)** to learn how GRPO improves accuracy through exploration and reward optimization.

---

## Theory Deep-Dive

For a deeper understanding of SFT and its role in the training pipeline, see:
- **TUTORIAL.md Chapter 3**: "From Completion to Instruction Following"
  - Section 3.2: Supervised Fine-Tuning (SFT)
  - Section 3.3: DeepSeek's Cold-Start SFT
  - Section 3.4: The Alignment Tax

This covers the theoretical foundations of why SFT works and the design decisions behind it.
