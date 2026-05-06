# Tutorial 04: Pre-training a Small Language Model

## What You'll Learn

In this tutorial, you will learn how to:

- Understand why we train a small model from scratch
- Configure model architecture and training hyperparameters
- Follow the training loop logic and gradient accumulation
- Understand the learning rate schedule (warmup + cosine decay)
- Run pre-training and interpret the results
- Analyze loss curves and generated samples

## Prerequisites

- Completed [01_OVERVIEW.md](01_OVERVIEW.md) - Understanding the pipeline
- Completed [02_SETUP.md](02_SETUP.md) - Environment installed
- Completed [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md) - Data prepared in `data/pretrain/`

## Estimated Time

- **Understanding the code**: ~30 minutes
- **Training the model**: 4-6 hours (depending on hardware)
- **Total**: 4.5-6.5 hours

---

## 1. Why Train a Small Model?

You might wonder: why train a 50M parameter model when we could just use pre-trained weights?

### Educational Value

Training from scratch teaches you:
- **Loss dynamics**: See how loss evolves from random initialization
- **Learning rate sensitivity**: Understand why warmup and decay matter
- **Compute patterns**: Learn what "tokens per second" means practically
- **Failure modes**: Recognize when training is going wrong

### Understanding the Full Pipeline

When you train Phase 2 (SFT) and Phase 3 (RL), you'll have deeper intuition because you watched your base model learn language from scratch.

### Practical Considerations

- **50M parameters** fits comfortably on a MacBook or modest GPU
- **5,000 iterations** completes in a few hours
- **100K samples** is enough to learn basic language patterns

---

## 2. Configuration: configs/small_50m.yaml

The configuration file defines both model architecture and training settings:

```yaml
# configs/small_50m.yaml

model:
  n_layers: 6          # 6 transformer blocks
  n_heads: 6           # 6 attention heads per block
  n_embd: 384          # Hidden dimension
  block_size: 512      # Maximum sequence length
  vocab_size: 50257    # GPT-2 tokenizer vocabulary
  dropout: 0.1         # Dropout rate
  bias: true           # Use bias in linear layers

training:
  # Batch settings
  batch_size: 32                       # Samples per micro-batch
  gradient_accumulation_steps: 4       # Accumulate before update
  effective_batch_size: 128            # = 32 * 4

  # Learning rate schedule
  learning_rate: 6e-4                  # Peak learning rate
  min_learning_rate: 6e-5              # Final learning rate
  warmup_iters: 500                    # Linear warmup iterations
  lr_decay_iters: 5000                 # Cosine decay length

  # Training duration
  max_iters: 5000                      # Total training iterations
  eval_interval: 250                   # Evaluate every N iters
  eval_iters: 100                      # Batches for evaluation
  log_interval: 10                     # Log every N iters

  # Optimization
  weight_decay: 0.1                    # AdamW weight decay
  beta1: 0.9                           # Adam beta1
  beta2: 0.95                          # Adam beta2
  grad_clip: 1.0                       # Gradient norm clipping

  # Checkpointing
  checkpoint_interval: 1000
  checkpoint_dir: "checkpoints/small_50m"

data:
  train_path: "data/pretrain/train.bin"
  val_path: "data/pretrain/val.bin"
```

### Understanding Key Parameters

| Parameter | Value | Why This Value? |
|-----------|-------|-----------------|
| `n_layers: 6` | 6 | Enough depth for language, not too expensive |
| `n_heads: 6` | 6 | Divides evenly into 384 (64 per head) |
| `n_embd: 384` | 384 | Hidden dim = n_heads * head_dim |
| `batch_size: 32` | 32 | Fits in memory comfortably |
| `grad_accumulation: 4` | 4 | Effective batch = 128 for stable training |
| `learning_rate: 6e-4` | 6e-4 | Standard for small transformers |
| `warmup_iters: 500` | 500 | 10% of training for warmup |
| `max_iters: 5000` | 5000 | ~50M tokens seen (effective_batch * block_size * iters) |

---

## 3. TrainConfig Dataclass

The `TrainConfig` dataclass in `src/training/pretrain.py` provides typed configuration:

```python
@dataclass
class TrainConfig:
    """Training configuration."""
    # Model
    n_layers: int = 6
    n_heads: int = 6
    n_embd: int = 384
    block_size: int = 512
    vocab_size: int = 50257
    dropout: float = 0.1

    # Training
    batch_size: int = 32
    gradient_accumulation_steps: int = 4
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    warmup_iters: int = 500
    max_iters: int = 5000
    lr_decay_iters: int = 5000

    # Optimization
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Assessment
    assess_interval: int = 250
    assess_iters: int = 100
    log_interval: int = 10

    # Checkpointing
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "checkpoints/small_50m"

    # Data
    train_path: str = "data/pretrain/train.bin"
    val_path: str = "data/pretrain/val.bin"

    # Reproducibility
    seed: int = 42
```

The `from_yaml()` class method loads configuration from YAML files, making it easy to experiment with different settings.

---

## 4. The train() Function Flow

The main training logic lives in `src/training/pretrain.py`. Here's the flow:

### Step 1: Setup

```python
def train(config: TrainConfig, resume_from: Optional[str] = None):
    # Set seeds for reproducibility
    mx.random.seed(config.seed)
    np.random.seed(config.seed)

    # Create checkpoint directory
    os.makedirs(config.checkpoint_dir, exist_ok=True)
```

### Step 2: Load Data

```python
    # Load data using memory-mapped files
    print("Loading data...")
    train_data = PretrainDataset(config.train_path, config.block_size)
    val_data = PretrainDataset(config.val_path, config.block_size)
```

### Step 3: Create Model

```python
    # Create model with specified architecture
    print("Creating model...")
    model_config = GPTConfig(
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        n_embd=config.n_embd,
        block_size=config.block_size,
        vocab_size=config.vocab_size,
        dropout=config.dropout,
    )
    model = GPT(model_config)
    print(f"Model parameters: {model.num_parameters():,}")
```

### Step 4: Create Optimizer

```python
    # AdamW optimizer with weight decay
    optimizer = optim.AdamW(
        learning_rate=config.learning_rate,
        betas=[config.beta1, config.beta2],
        weight_decay=config.weight_decay,
    )
```

### Step 5: Define Loss Function

```python
    # MLX value_and_grad for efficient gradient computation
    def loss_fn(model, x, y):
        _, loss = model(x, y)
        return loss

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
```

### Step 6: Training Loop with Gradient Accumulation

```python
    for iter_num in range(start_iter, config.max_iters):
        # Update learning rate based on schedule
        lr = get_lr_schedule(iter_num, ...)
        optimizer.learning_rate = lr

        # Gradient accumulation loop
        total_loss = 0.0
        for micro_step in range(config.gradient_accumulation_steps):
            x, y = train_data.get_batch(config.batch_size)
            loss, grads = loss_and_grad_fn(model, x, y)
            total_loss += loss.item()

            # Accumulate gradients
            if micro_step == 0:
                accumulated_grads = grads
            else:
                accumulated_grads = {
                    k: accumulated_grads[k] + grads[k]
                    for k in grads
                }

        # Average gradients
        accumulated_grads = {
            k: v / config.gradient_accumulation_steps
            for k, v in accumulated_grads.items()
        }
```

### Step 7: Gradient Clipping and Update

```python
        # Compute gradient norm
        grad_norm = sum(
            mx.sum(g ** 2).item() for g in accumulated_grads.values()
        ) ** 0.5

        # Clip gradients if needed
        if config.grad_clip > 0:
            clip_coef = config.grad_clip / (grad_norm + 1e-6)
            if clip_coef < 1:
                accumulated_grads = {
                    k: v * clip_coef for k, v in accumulated_grads.items()
                }

        # Update model weights
        optimizer.update(model, accumulated_grads)
```

### Step 8: Periodic Evaluation and Checkpointing

```python
        # Evaluate every assess_interval iterations
        if iter_num > 0 and iter_num % config.assess_interval == 0:
            losses = estimate_loss(model, train_data, val_data, config)
            print(f"iter {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

            # Save best model
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_path = os.path.join(config.checkpoint_dir, "best.npz")
                mx.savez(save_path, ...)

        # Regular checkpoints
        if iter_num > 0 and iter_num % config.checkpoint_interval == 0:
            save_path = os.path.join(config.checkpoint_dir, f"iter_{iter_num}.npz")
            mx.savez(save_path, ...)
```

---

## 5. Learning Rate Schedule

The learning rate follows a **warmup + cosine decay** schedule:

```python
def get_lr_schedule(
    step: int,
    warmup_iters: int,
    lr_decay_iters: int,
    learning_rate: float,
    min_learning_rate: float,
) -> float:
    # Phase 1: Linear warmup
    if step < warmup_iters:
        return learning_rate * step / warmup_iters

    # Phase 3: Constant minimum after decay
    if step > lr_decay_iters:
        return min_learning_rate

    # Phase 2: Cosine decay
    decay_ratio = (step - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_learning_rate + coeff * (learning_rate - min_learning_rate)
```

### Visual Representation

```
Learning Rate
     ^
6e-4 |        /\
     |       /  \
     |      /    \__
     |     /         \__
     |    /              \__
6e-5 |___/                   \________________
     +---------------------------------------------> Iterations
         0   500                5000
         |    |                  |
     warmup  peak            decay complete
```

### Why This Schedule?

- **Warmup (0-500)**: Prevents early instability when model weights are random
- **Cosine decay (500-5000)**: Smooth reduction allows fine-grained learning
- **Minimum LR (6e-5)**: Prevents complete stopping while maintaining stability

---

## 6. Running Training

### Standard Training

```bash
python scripts/02_train_small.py
```

### With Custom Config

```bash
python scripts/02_train_small.py --config configs/small_50m.yaml
```

### Quick Test (100 iterations)

```bash
python scripts/02_train_small.py --quick
```

### Resume from Checkpoint

```bash
python scripts/02_train_small.py --resume checkpoints/small_50m/iter_2000.npz
```

### Expected Console Output

```
============================================================
Phase 1: Small Model Pre-training (50M parameters)
============================================================
Loaded config from configs/small_50m.yaml

Model config:
  Layers: 6
  Heads: 6
  Embedding dim: 384
  Block size: 512
  Vocab size: 50257

Training config:
  Batch size: 32
  Gradient accumulation: 4
  Learning rate: 0.0006
  Max iterations: 5000

------------------------------------------------------------
Starting training...
------------------------------------------------------------
Loading data...
Loaded 45,000,000 tokens from data/pretrain/train.bin
Loaded 5,000,000 tokens from data/pretrain/val.bin
Creating model...
Model parameters: 49,152,000
Starting training from iteration 0...

iter 0: loss 10.8234, lr 0.00e+00, grad_norm 45.23, tokens/sec 12543
iter 10: loss 10.4521, lr 1.20e-05, grad_norm 38.91, tokens/sec 15234
iter 20: loss 9.8765, lr 2.40e-05, grad_norm 32.45, tokens/sec 15456
...
```

---

## 7. What to Expect: Loss Progression

### Typical Loss Curve

| Iteration | Loss | What's Happening |
|-----------|------|------------------|
| 0 | ~10.8 | Random predictions (ln(50257) = 10.8) |
| 100 | ~9.5 | Learning common tokens |
| 500 | ~7.0 | Learning basic word patterns |
| 1000 | ~6.0 | Learning phrases |
| 2000 | ~5.0 | Learning sentence structure |
| 3000 | ~4.5 | Learning coherent text |
| 4000 | ~4.0 | Refining patterns |
| 5000 | ~3.5 | Final refinement |

### Understanding the Numbers

- **Loss 10.8**: Entropy of uniform distribution over 50K vocab = log(50257) = 10.82
- **Loss 3.5**: Model is ~1000x more confident than random (e^(10.8-3.5) = ~1400)

### Signs of Healthy Training

- Loss decreases steadily (with some noise)
- Gradient norm stays bounded (typically < 10 after warmup)
- Train and val loss stay close (no severe overfitting)
- Tokens/sec remains consistent

### Warning Signs

- **Loss spikes dramatically**: Learning rate too high
- **Loss doesn't decrease**: Learning rate too low, or data issue
- **Val loss increases while train decreases**: Overfitting
- **NaN loss**: Numerical instability, reduce learning rate

---

## 8. Interpreting Generated Samples

After training, the script generates sample completions:

```
============================================================
Generating samples from trained model...
============================================================

Prompt: The meaning of life is
Generated: The meaning of life is to be found in the pursuit of knowledge and
understanding. The more we learn, the more we realize how much we don't know.

Prompt: Once upon a time, there was a
Generated: Once upon a time, there was a small village in the mountains where
the people lived in harmony with nature. They grew their own food and...

Prompt: In mathematics, we can prove that
Generated: In mathematics, we can prove that the sum of two even numbers is
always even. This is because an even number can be written as 2k for some...
```

### Quality Indicators

**Early training (iter 100)**:
```
The meaning of life is the the the and to a the
```
- Repetitive, no coherence

**Mid training (iter 2000)**:
```
The meaning of life is something that we can find in our daily
```
- Basic grammar, but generic

**Late training (iter 5000)**:
```
The meaning of life is to be found in the relationships we build
```
- Coherent, topically relevant

---

## 9. Output Files

After training completes, you'll have:

```
checkpoints/small_50m/
  best.npz       # Best validation loss checkpoint
  iter_1000.npz  # Checkpoint at iteration 1000
  iter_2000.npz  # Checkpoint at iteration 2000
  iter_3000.npz  # Checkpoint at iteration 3000
  iter_4000.npz  # Checkpoint at iteration 4000
  final.npz      # Final model after 5000 iterations
```

---

## 10. Checkpoint Questions

Before proceeding to SFT, ensure you can answer:

1. **Why do we use gradient accumulation?**
   - Answer: To simulate larger batch sizes (effective_batch = batch_size * accumulation_steps) without requiring more memory

2. **What is the learning rate at iteration 0? At iteration 500?**
   - Answer: 0 at iteration 0 (warmup starts from 0), 6e-4 at iteration 500 (peak)

3. **Why does loss start at ~10.8?**
   - Answer: ln(vocab_size) = ln(50257) = 10.82, which is the cross-entropy of a uniform distribution

4. **What does gradient clipping prevent?**
   - Answer: Prevents unstable updates from very large gradients, which can cause training to diverge

5. **What's saved in each checkpoint?**
   - Answer: Model weights, optimizer state, iteration number, and model config

---

## Next Steps

Congratulations! You've trained a language model from scratch. The model can generate text but doesn't follow instructions or reason through problems.

Continue to [05_SFT.md](05_SFT.md) to learn how to fine-tune your model on chain-of-thought examples.
