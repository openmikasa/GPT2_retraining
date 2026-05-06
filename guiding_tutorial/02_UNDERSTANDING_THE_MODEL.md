# Understanding the Model Architecture

This document provides a comprehensive walkthrough of the GPT model implementation in `src/model/gpt.py`. You will learn how each component works together to create a language model capable of generating text.

---

## What You'll Learn

- How the GPTConfig dataclass controls model architecture
- The mechanics of causal self-attention and why it's "causal"
- How the MLP layer expands and contracts representations
- The pre-norm transformer block pattern
- How embeddings flow through the model to produce predictions
- How autoregressive generation works with temperature and sampling

## Prerequisites

- Completed [00_OVERVIEW.md](./00_OVERVIEW.md) - Understanding of project goals
- Completed [01_SETUP.md](./01_SETUP.md) - Environment configured and working

## Estimated Time

~1 hour reading (includes examining referenced code)

---

## 1. GPTConfig Dataclass

The `GPTConfig` dataclass defines all hyperparameters that control the model architecture. Every architectural decision flows from this configuration.

**Location:** `src/model/gpt.py`, lines 14-35

```python
@dataclass
class GPTConfig:
    n_layers: int = 6        # Number of transformer blocks stacked
    n_heads: int = 6         # Number of attention heads per block
    n_embd: int = 384        # Embedding dimension (hidden size)
    block_size: int = 512    # Maximum sequence length (context window)
    vocab_size: int = 50257  # GPT-2 tokenizer vocabulary size
    dropout: float = 0.1     # Dropout probability for regularization
    bias: bool = True        # Whether to use bias in linear layers
```

### Parameter Explanations

| Parameter | Purpose | Impact |
|-----------|---------|--------|
| `n_layers` | Depth of the model | More layers = more reasoning capacity, but slower |
| `n_heads` | Parallel attention patterns | Each head can learn different relationships |
| `n_embd` | Width of representations | Must be divisible by `n_heads` |
| `block_size` | Context window | Limits how far back the model can "see" |
| `vocab_size` | Token dictionary size | 50257 matches GPT-2 tokenizer |
| `dropout` | Regularization strength | Higher = more regularization |
| `bias` | Learnable offsets | Can be disabled for some efficiency gains |

### Predefined Configurations

The `from_name()` class method provides preset configurations:

```python
@classmethod
def from_name(cls, name: str) -> "GPTConfig":
    configs = {
        "gpt2": GPTConfig(n_layers=12, n_heads=12, n_embd=768, block_size=1024),
        "small-50m": GPTConfig(n_layers=6, n_heads=6, n_embd=384, block_size=512),
    }
    return configs[name]
```

**Key insight:** The `small-50m` config is designed for training on consumer hardware. With 6 layers, 6 heads, and 384 embedding dimensions, it produces approximately 50 million parameters - a good balance between capability and trainability.

For the full configuration used in training, see `configs/small_50m.yaml`.

---

## 2. CausalSelfAttention Block

Self-attention is the core mechanism that allows the model to weigh the importance of different tokens when processing each position. The "causal" part means each position can only attend to previous positions - it cannot look into the future.

**Location:** `src/model/gpt.py`, lines 38-90

### Key Line 1: Combined QKV Projection

```python
self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
```

This single linear layer produces Query, Key, and Value vectors simultaneously. Instead of three separate `(n_embd -> n_embd)` projections, we use one `(n_embd -> 3 * n_embd)` projection and split the output:

```python
qkv = self.c_attn(x)
q, k, v = mx.split(qkv, 3, axis=-1)
```

**Why combine them?** Efficiency. One matrix multiplication is faster than three, and the weights are stored contiguously in memory.

### Key Line 2: Scale Factor

```python
self.scale = 1.0 / math.sqrt(self.head_dim)
```

The attention scores are scaled by `1/sqrt(head_dim)` to prevent the dot products from growing too large as the dimension increases. Without scaling, the softmax would produce near-one-hot distributions, making gradients vanish.

```python
# head_dim = n_embd // n_heads = 384 // 6 = 64
# scale = 1 / sqrt(64) = 0.125
att = (q @ k.transpose(0, 1, 3, 2)) * self.scale
```

### Key Line 3: Causal Mask Creation

```python
mask = mx.triu(mx.full((T, T), float("-inf")), k=1)
```

This creates an upper-triangular matrix of negative infinity values. When added to attention scores before softmax, positions above the diagonal become zero probability:

```
Position:  0    1    2    3
    0    [ 0, -inf, -inf, -inf]   # Position 0 can only see position 0
    1    [ 0,   0,  -inf, -inf]   # Position 1 can see 0 and 1
    2    [ 0,   0,    0,  -inf]   # Position 2 can see 0, 1, and 2
    3    [ 0,   0,    0,    0 ]   # Position 3 can see all previous
```

### Multi-Head Attention: Split and Combine

The input is reshaped to separate heads, attention is computed per-head, then heads are concatenated:

```python
# Reshape: (B, T, n_embd) -> (B, n_heads, T, head_dim)
q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

# ... attention computation per head ...

# Recombine: (B, n_heads, T, head_dim) -> (B, T, n_embd)
y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
```

Each of the 6 heads operates on a 64-dimensional subspace (384/6=64), learning different attention patterns. The output projection `c_proj` mixes information across heads.

---

## 3. MLP Layer

The MLP (Multi-Layer Perceptron) applies a position-wise feed-forward transformation. It expands the representation to a higher dimension, applies a non-linearity, then projects back down.

**Location:** `src/model/gpt.py`, lines 93-107

```python
class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.c_fc(x)      # Expand: 384 -> 1536
        x = nn.gelu(x)        # Non-linearity
        x = self.c_proj(x)    # Project back: 1536 -> 384
        x = self.dropout(x)
        return x
```

### The 4x Expansion Factor

The intermediate dimension is 4 times the embedding dimension. This is a design choice from the original Transformer paper:

- Input: `n_embd = 384`
- Hidden: `4 * n_embd = 1536`
- Output: `n_embd = 384`

The expansion gives the network more capacity to learn complex transformations before compressing back to the original dimension.

### GELU Activation

GELU (Gaussian Error Linear Unit) is smoother than ReLU and has become the standard for transformer models. Unlike ReLU which hard-clips at zero, GELU provides a soft gating based on the input value:

```python
x = nn.gelu(x)  # Smooth non-linearity
```

---

## 4. TransformerBlock: Pre-Norm Architecture

The TransformerBlock combines attention and MLP with residual connections. This implementation uses **pre-norm** architecture, where layer normalization comes before each sub-layer.

**Location:** `src/model/gpt.py`, lines 110-123

```python
class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        x = x + self.attn(self.ln_1(x), mask)  # Pre-norm attention
        x = x + self.mlp(self.ln_2(x))         # Pre-norm MLP
        return x
```

### Pre-Norm vs Post-Norm

**Pre-Norm (used here):**
```
x = x + sublayer(LayerNorm(x))
```

**Post-Norm (original Transformer):**
```
x = LayerNorm(x + sublayer(x))
```

Pre-norm has become preferred because:
1. **Easier to train:** Gradients flow more smoothly through the residual path
2. **More stable:** Normalization prevents internal covariate shift before each sublayer
3. **Scales better:** Deep models train more reliably with pre-norm

The residual connections (`x = x + ...`) allow gradients to flow directly through the network, making it possible to train very deep models.

---

## 5. GPT Class Assembly

The GPT class assembles all components into a complete language model.

**Location:** `src/model/gpt.py`, lines 126-206

### Embedding Layers

```python
self.wte = nn.Embedding(config.vocab_size, config.n_embd)  # Token embeddings
self.wpe = nn.Embedding(config.block_size, config.n_embd)  # Position embeddings
```

- **wte (word token embeddings):** Maps each token ID to a learned 384-dimensional vector
- **wpe (word position embeddings):** Maps each position (0 to 511) to a learned 384-dimensional vector

### Forward Pass Flow

```python
def __call__(self, idx, targets=None):
    B, T = idx.shape

    # 1. Get embeddings
    pos = mx.arange(0, T)
    tok_emb = self.wte(idx)      # (B, T, 384) - what tokens are present
    pos_emb = self.wpe(pos)      # (T, 384) - where they are
    x = self.drop(tok_emb + pos_emb)  # Combine with dropout

    # 2. Apply transformer blocks
    for block in self.blocks:
        x = block(x)             # Each block refines the representation

    # 3. Final layer norm and output projection
    x = self.ln_f(x)             # Final normalization
    logits = self.lm_head(x)     # (B, T, vocab_size) - probability over vocabulary
```

### Weight Tying

```python
self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
self.lm_head.weight = self.wte.weight  # Share weights with input embeddings
```

The output projection shares weights with the input token embeddings. This:
1. Reduces parameter count significantly (384 * 50257 = ~19M parameters saved)
2. Creates symmetry: similar tokens in embedding space produce similar outputs
3. Improves generalization empirically

### Loss Computation

When targets are provided, cross-entropy loss is computed:

```python
if targets is not None:
    logits_flat = logits.reshape(-1, logits.shape[-1])
    targets_flat = targets.reshape(-1)
    loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction='mean')
```

---

## 6. Generation: The `generate()` Method

The `generate()` method implements autoregressive text generation with various sampling strategies.

**Location:** `src/model/gpt.py`, lines 208-277

```python
def generate(
    self,
    idx: mx.array,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    stop_tokens: Optional[list] = None,
) -> mx.array:
```

### Parameters Explained

| Parameter | Purpose | Effect |
|-----------|---------|--------|
| `idx` | Starting tokens | The prompt to continue from |
| `max_new_tokens` | Generation length | Maximum tokens to generate |
| `temperature` | Randomness control | <1.0 = more deterministic, >1.0 = more random |
| `top_k` | Top-K sampling | Only sample from K most likely tokens |
| `top_p` | Nucleus sampling | Only sample from tokens comprising P probability mass |
| `stop_tokens` | Early stopping | Stop when these tokens are generated (e.g., EOS) |

### Generation Loop

```python
for _ in range(max_new_tokens):
    # Crop context if it exceeds block_size
    idx_cond = idx if idx.shape[1] <= self.config.block_size else idx[:, -self.config.block_size:]

    # Get prediction for next token
    logits, _ = self(idx_cond)
    logits = logits[:, -1, :]  # Only need last position

    # Apply temperature
    if temperature != 1.0:
        logits = logits / temperature

    # ... apply top_k/top_p filtering ...

    # Sample and append
    probs = mx.softmax(logits, axis=-1)
    idx_next = mx.random.categorical(mx.log(probs + 1e-10), axis=-1)
    idx = mx.concatenate([idx, idx_next.reshape(-1, 1)], axis=1)
```

### Temperature Intuition

Temperature divides the logits before softmax:
- **temperature = 0.5:** Logits are doubled, making peaks sharper (more confident)
- **temperature = 1.0:** Unchanged (baseline)
- **temperature = 2.0:** Logits are halved, flattening the distribution (more random)

### Top-K vs Top-P Sampling

**Top-K:** Keep only the K highest probability tokens, set others to -inf
```python
v, _ = mx.topk(logits, min(top_k, logits.shape[-1]))
logits = mx.where(logits < v[:, -1:], float('-inf'), logits)
```

**Top-P (Nucleus):** Keep the smallest set of tokens whose cumulative probability exceeds P
- More adaptive than top-k: uses fewer tokens when confident, more when uncertain

---

## 7. Deeper Theory

For a more detailed theoretical treatment of transformer architecture, attention mechanisms, and language modeling, see:

- [TUTORIAL.md - Chapter 1: Language Model Fundamentals](../TUTORIAL.md#chapter-1)

---

## Checkpoint: Verify Your Understanding

Before proceeding, ensure you can answer these questions:

1. **Configuration:** What happens if `n_embd` is not divisible by `n_heads`? (Hint: check the assertion in `CausalSelfAttention.__init__`)

2. **Attention:** Why do we use `-inf` in the causal mask instead of `0`? What would happen if we used `0`?

3. **MLP:** If `n_embd = 384`, what are the input and output dimensions of `c_fc` and `c_proj`?

4. **Pre-Norm:** In the TransformerBlock, which comes first: LayerNorm or the attention/MLP operation?

5. **Weight Tying:** Which two components share the same weight matrix? Why is this beneficial?

6. **Generation:** If you want more creative/random outputs, should you increase or decrease temperature?

### Answers

1. The model will fail with an assertion error. Each head needs an integer number of dimensions (`head_dim = n_embd // n_heads`).

2. After softmax, `-inf` becomes 0 probability, while `0` would still contribute some probability mass. Using `-inf` ensures future positions have exactly zero influence.

3. `c_fc`: input 384, output 1536 (4x expansion). `c_proj`: input 1536, output 384.

4. LayerNorm comes first (pre-norm): `self.attn(self.ln_1(x))`

5. `wte` (input token embeddings) and `lm_head` (output projection) share weights. Benefits: parameter efficiency and semantic consistency.

6. Increase temperature for more randomness (temperature > 1.0).

---

## Next Steps

Now that you understand the model architecture, continue to:
- [03_TRAINING_LOOP.md](./03_TRAINING_LOOP.md) - How the model learns from data
