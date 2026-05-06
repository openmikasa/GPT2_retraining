# GPT Architecture: Visual Reference

## Quick Reference

| Model | Layers | Heads | Embedding | Block Size | Parameters |
|-------|--------|-------|-----------|------------|------------|
| **small-50m** | 6 | 6 | 384 | 512 | ~50M |
| **gpt2** | 12 | 12 | 768 | 1024 | ~124M |
| **gpt2-medium** | 24 | 16 | 1024 | 1024 | ~350M |
| **gpt2-large** | 36 | 20 | 1280 | 1024 | ~774M |
| **gpt2-xl** | 48 | 25 | 1600 | 1024 | ~1.5B |

---

## 1. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              GPT MODEL                                       │
│                                                                              │
│  Input: Token IDs                                                            │
│  ┌─────────────────┐                                                         │
│  │ [23, 456, 12, …]│  shape: (B, T) = (batch_size, sequence_length)         │
│  └────────┬────────┘                                                         │
│           │                                                                  │
│           ▼                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                     EMBEDDING LAYER                                  │    │
│  │  ┌───────────────────┐    ┌───────────────────┐                     │    │
│  │  │ Token Embeddings  │ +  │ Position Embeddings│                     │    │
│  │  │   wte (V × D)     │    │    wpe (T × D)     │                     │    │
│  │  │  50257 × 768      │    │   1024 × 768       │                     │    │
│  │  └───────────────────┘    └───────────────────┘                     │    │
│  │            ↓                                                         │    │
│  │      Dropout(0.1)                                                    │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│           │                                                                  │
│           ▼  shape: (B, T, D) = (batch_size, seq_len, 768)                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    TRANSFORMER BLOCKS × N                            │    │
│  │                                                                      │    │
│  │    ┌──────────────────────────────────────────────────────────┐     │    │
│  │    │  Block 0                                                  │     │    │
│  │    │    x = x + Attention(LayerNorm(x))                       │     │    │
│  │    │    x = x + MLP(LayerNorm(x))                             │     │    │
│  │    └──────────────────────────────────────────────────────────┘     │    │
│  │    ┌──────────────────────────────────────────────────────────┐     │    │
│  │    │  Block 1                                                  │     │    │
│  │    │    ...                                                    │     │    │
│  │    └──────────────────────────────────────────────────────────┘     │    │
│  │                            ⋮                                         │    │
│  │    ┌──────────────────────────────────────────────────────────┐     │    │
│  │    │  Block N-1                                                │     │    │
│  │    │    ...                                                    │     │    │
│  │    └──────────────────────────────────────────────────────────┘     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│           │                                                                  │
│           ▼                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                      FINAL LAYER NORM                                │    │
│  │                         ln_f (D)                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│           │                                                                  │
│           ▼                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                      OUTPUT PROJECTION                               │    │
│  │                   lm_head (D × V) = (768 × 50257)                   │    │
│  │                                                                      │    │
│  │              ⚠️  Weight-tied with wte (shares parameters)           │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│           │                                                                  │
│           ▼                                                                  │
│  Output: Logits                                                              │
│  ┌─────────────────┐                                                         │
│  │ shape: (B,T,V)  │  = (batch_size, seq_len, vocab_size)                   │
│  └─────────────────┘                                                         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Transformer Block (Pre-Norm)

```
                              Input x
                                 │
                                 │  shape: (B, T, D)
                                 │
          ┌──────────────────────┼──────────────────────┐
          │                      │                       │
          │                      ▼                       │
          │              ┌───────────────┐               │
          │              │  LayerNorm    │               │
          │              │   ln_1 (D)    │               │
          │              └───────┬───────┘               │
          │                      │                       │
          │                      ▼                       │
          │     ┌────────────────────────────────┐       │
          │     │    Causal Self-Attention       │       │
          │     │                                │       │
          │     │  Q, K, V = Linear(x) split 3   │       │
          │     │  Attention = softmax(QK^T/√d)V │       │
          │     │  Output = Linear(Attention)    │       │
          │     └────────────────┬───────────────┘       │
          │                      │                       │
          │                      ▼                       │
          │              ┌───────────────┐               │
          │              │   Dropout     │               │
          │              └───────┬───────┘               │
          │                      │                       │
          └──────────┬───────────┘                       │
                     │  (residual connection)            │
                     ▼                                   │
                    (+)◄─────────────────────────────────┘
                     │
                     │
          ┌──────────┼──────────────────────────┐
          │          │                           │
          │          ▼                           │
          │  ┌───────────────┐                   │
          │  │  LayerNorm    │                   │
          │  │   ln_2 (D)    │                   │
          │  └───────┬───────┘                   │
          │          │                           │
          │          ▼                           │
          │  ┌───────────────────────────┐       │
          │  │          MLP              │       │
          │  │                           │       │
          │  │  c_fc:  D → 4D (expand)   │       │
          │  │  GELU activation          │       │
          │  │  c_proj: 4D → D (project) │       │
          │  │  Dropout                  │       │
          │  └───────────┬───────────────┘       │
          │              │                       │
          └──────┬───────┘                       │
                 │  (residual connection)        │
                 ▼                               │
                (+)◄─────────────────────────────┘
                 │
                 │
                 ▼
            Output x
```

---

## 3. Multi-Head Causal Self-Attention

```
                            Input x: (B, T, D)
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │     c_attn: Linear(D, 3D)    │
                    │         768 → 2304           │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
                    ▼              ▼              ▼
               ┌────────┐    ┌────────┐    ┌────────┐
               │   Q    │    │   K    │    │   V    │
               │(B,T,D) │    │(B,T,D) │    │(B,T,D) │
               └───┬────┘    └───┬────┘    └───┬────┘
                   │             │             │
                   ▼             ▼             ▼
            ┌─────────────────────────────────────────┐
            │         Reshape to Multi-Head           │
            │                                         │
            │   (B, T, D) → (B, n_heads, T, head_dim) │
            │   (B, T, 768) → (B, 12, T, 64)          │
            └─────────────────────────────────────────┘
                   │             │             │
                   ▼             ▼             ▼
            ┌───────────┐ ┌───────────┐ ┌───────────┐
            │ Q: (B,H,  │ │ K: (B,H,  │ │ V: (B,H,  │
            │    T,d_k) │ │    T,d_k) │ │    T,d_k) │
            └─────┬─────┘ └─────┬─────┘ └─────┬─────┘
                  │             │             │
                  └──────┬──────┘             │
                         │                    │
                         ▼                    │
            ┌────────────────────────┐        │
            │    Attention Scores    │        │
            │                        │        │
            │   scores = Q @ K^T     │        │
            │         ─────────      │        │
            │          √d_k          │        │
            │                        │        │
            │   shape: (B, H, T, T)  │        │
            └───────────┬────────────┘        │
                        │                     │
                        ▼                     │
            ┌────────────────────────┐        │
            │     Causal Mask        │        │
            │                        │        │
            │  ┌─────────────────┐   │        │
            │  │ 0  -∞  -∞  -∞  │   │        │
            │  │ 0   0  -∞  -∞  │   │        │
            │  │ 0   0   0  -∞  │   │        │
            │  │ 0   0   0   0  │   │        │
            │  └─────────────────┘   │        │
            │                        │        │
            │  scores = scores + mask│        │
            └───────────┬────────────┘        │
                        │                     │
                        ▼                     │
            ┌────────────────────────┐        │
            │ softmax(scores, dim=-1)│        │
            │                        │        │
            │  → attention weights   │        │
            │    shape: (B, H, T, T) │        │
            └───────────┬────────────┘        │
                        │                     │
                        ▼                     │
            ┌────────────────────────┐        │
            │     Dropout(0.1)       │        │
            └───────────┬────────────┘        │
                        │                     │
                        └─────────┬───────────┘
                                  │
                                  ▼
                    ┌────────────────────────┐
                    │   output = attn @ V    │
                    │                        │
                    │   shape: (B, H, T, d_k)│
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │  Reshape & Concatenate │
                    │                        │
                    │  (B,H,T,d_k) → (B,T,D) │
                    │  (B,12,T,64) → (B,T,768│
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │  c_proj: Linear(D, D)  │
                    │       768 → 768        │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │     Dropout(0.1)       │
                    └───────────┬────────────┘
                                │
                                ▼
                          Output: (B, T, D)
```

---

## 4. Parameter Count Breakdown

### GPT-2 (124M Parameters)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PARAMETER BREAKDOWN                                  │
│                           GPT-2 (124M)                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  EMBEDDINGS                                                                  │
│  ├── wte (token):     50257 × 768  = 38,597,376    (31.1%)                  │
│  └── wpe (position):   1024 × 768  =    786,432    ( 0.6%)                  │
│                                    ─────────────                             │
│                        Subtotal:     39,383,808    (31.7%)                  │
│                                                                              │
│  TRANSFORMER BLOCKS (×12)                                                    │
│  Per block:                                                                  │
│  ├── ln_1:                    768 × 2  =      1,536                         │
│  ├── c_attn (QKV):    768 × 2304 + 2304  =  1,771,776                       │
│  ├── c_proj:          768 × 768  + 768   =    590,592                       │
│  ├── ln_2:                    768 × 2  =      1,536                         │
│  ├── c_fc:            768 × 3072 + 3072  =  2,362,368                       │
│  └── c_proj:         3072 × 768  + 768   =  2,360,064                       │
│                                          ───────────                         │
│                        Per block:          7,087,872                         │
│                        × 12 blocks:       85,054,464    (68.5%)             │
│                                                                              │
│  FINAL LAYER                                                                 │
│  └── ln_f:                    768 × 2  =      1,536    ( 0.0%)              │
│                                                                              │
│  OUTPUT HEAD                                                                 │
│  └── lm_head:         768 × 50257  = (TIED WITH wte, no extra params)       │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  TOTAL PARAMETERS:                    124,439,808    (124M)                 │
│                                                                              │
│  Memory (FP32):  ~475 MB                                                     │
│  Memory (FP16):  ~238 MB                                                     │
│  Memory (INT8):  ~119 MB                                                     │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Small-50M (Our Training Model)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PARAMETER BREAKDOWN                                  │
│                          Small-50M                                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Config: n_layers=6, n_heads=6, n_embd=384, block_size=512                  │
│                                                                              │
│  EMBEDDINGS                                                                  │
│  ├── wte (token):     50257 × 384  = 19,298,688    (37.8%)                  │
│  └── wpe (position):    512 × 384  =    196,608    ( 0.4%)                  │
│                                    ─────────────                             │
│                        Subtotal:     19,495,296    (38.2%)                  │
│                                                                              │
│  TRANSFORMER BLOCKS (×6)                                                     │
│  Per block:                                                                  │
│  ├── ln_1:                    384 × 2  =        768                         │
│  ├── c_attn (QKV):    384 × 1152 + 1152  =    443,520                       │
│  ├── c_proj:          384 × 384  + 384   =    147,840                       │
│  ├── ln_2:                    384 × 2  =        768                         │
│  ├── c_fc:            384 × 1536 + 1536  =    591,360                       │
│  └── c_proj:         1536 × 384  + 384   =    590,208                       │
│                                          ───────────                         │
│                        Per block:        1,774,464                           │
│                        × 6 blocks:      10,646,784    (20.8%)               │
│                                                                              │
│  FINAL LAYER                                                                 │
│  └── ln_f:                    384 × 2  =        768    ( 0.0%)              │
│                                                                              │
│  OUTPUT HEAD                                                                 │
│  └── lm_head:         384 × 50257  = (TIED WITH wte, no extra params)       │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  TOTAL PARAMETERS:                     51,097,984    (~51M)                 │
│                                                                              │
│  Memory (FP32):  ~195 MB                                                     │
│  Memory (FP16):  ~98 MB                                                      │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Data Flow Through the Model

```
┌────────────────────────────────────────────────────────────────────────────┐
│                           FORWARD PASS                                      │
│                                                                             │
│   "The cat sat"  →  Tokenizer  →  [464, 3797, 3332]                        │
│                                                                             │
│   Step 1: Token + Position Embedding                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │                                                                      │  │
│   │   Token IDs:    [464,      3797,     3332    ]                      │  │
│   │                   ↓          ↓         ↓                             │  │
│   │   wte lookup:   [───────────────────────────]  shape: (1, 3, 768)   │  │
│   │                           +                                          │  │
│   │   Position:     [ 0,        1,        2     ]                       │  │
│   │                   ↓          ↓         ↓                             │  │
│   │   wpe lookup:   [───────────────────────────]  shape: (3, 768)      │  │
│   │                           ↓                                          │  │
│   │   Combined:     [───────────────────────────]  shape: (1, 3, 768)   │  │
│   │                                                                      │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│   Step 2: Transformer Blocks (×12 for GPT-2)                                │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │                                                                      │  │
│   │   Each position attends to previous positions (causal)               │  │
│   │                                                                      │  │
│   │   Position 0 ("The"):  attends to [0]                               │  │
│   │   Position 1 ("cat"):  attends to [0, 1]                            │  │
│   │   Position 2 ("sat"):  attends to [0, 1, 2]                         │  │
│   │                                                                      │  │
│   │   Attention Pattern (T=3):                                           │  │
│   │   ┌───────────────────────┐                                          │  │
│   │   │        Key Positions  │                                          │  │
│   │   │         0    1    2   │                                          │  │
│   │   │   Q  ┌─────────────┐  │                                          │  │
│   │   │   0  │ ✓    ✗    ✗ │  │                                          │  │
│   │   │   1  │ ✓    ✓    ✗ │  │                                          │  │
│   │   │   2  │ ✓    ✓    ✓ │  │                                          │  │
│   │   │      └─────────────┘  │                                          │  │
│   │   └───────────────────────┘                                          │  │
│   │                                                                      │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│   Step 3: Output Projection                                                 │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │                                                                      │  │
│   │   ln_f:      LayerNorm           shape: (1, 3, 768)                 │  │
│   │   lm_head:   Linear(768, 50257)  shape: (1, 3, 50257)               │  │
│   │                                                                      │  │
│   │   Output: logits for each position                                   │  │
│   │   ┌──────────────────────────────────────────────────────────────┐  │  │
│   │   │ Position 0: 50257 logits → next token after "The"            │  │  │
│   │   │ Position 1: 50257 logits → next token after "The cat"        │  │  │
│   │   │ Position 2: 50257 logits → next token after "The cat sat"    │  │  │
│   │   └──────────────────────────────────────────────────────────────┘  │  │
│   │                                                                      │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                    ↓                                        │
│   Step 4: Next Token Prediction                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │                                                                      │  │
│   │   Take logits at position 2: shape (50257,)                         │  │
│   │                     ↓                                                │  │
│   │   softmax → probabilities                                            │  │
│   │                     ↓                                                │  │
│   │   sample (or argmax) → token ID                                      │  │
│   │                     ↓                                                │  │
│   │   decode → "on" (or some other word)                                 │  │
│   │                                                                      │  │
│   │   Full sequence: "The cat sat on"                                    │  │
│   │                                                                      │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Training Configuration Comparison

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    TRAINING CONFIGURATIONS                                  │
├─────────────────┬─────────────────────┬─────────────────────┬──────────────┤
│                 │    PRE-TRAINING     │        SFT          │      RL      │
│                 │    (small-50m)      │     (gpt2-124m)     │    (GRPO)    │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Learning Rate   │       6e-4          │        1e-5         │     3e-6     │
│                 │   (aggressive)      │    (preserve LM)    │  (stable)    │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Batch Size      │        32           │          8          │      16      │
│ Grad Accum      │         4           │          4          │       2      │
│ Effective       │       128           │         32          │      32      │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Duration        │    5000 iters       │      3 epochs       │  2000 steps  │
│                 │    (~4-6 hrs)       │     (~2-3 hrs)      │  (~8-12 hrs) │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Weight Decay    │        0.1          │        0.01         │      -       │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Grad Clip       │        1.0          │        1.0          │     1.0      │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Warmup          │     500 iters       │       10%           │      -       │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ KL Coefficient  │         -           │         -           │    0.001     │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Samples/Q       │         -           │         -           │      8       │
├─────────────────┼─────────────────────┼─────────────────────┼──────────────┤
│ Temperature     │         -           │         -           │     1.0      │
└─────────────────┴─────────────────────┴─────────────────────┴──────────────┘
```

---

## 7. Memory Usage Estimates (M4 Max 64GB)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                         MEMORY ESTIMATION                                   │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  INFERENCE (FP16)                                                           │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │  Model Size    │  Weights   │  KV Cache (1K)  │  Total (~)            │ │
│  │────────────────┼────────────┼─────────────────┼───────────────────────│ │
│  │  50M           │   100 MB   │      50 MB      │    ~150 MB           │ │
│  │  124M          │   250 MB   │     150 MB      │    ~400 MB           │ │
│  │  350M          │   700 MB   │     400 MB      │    ~1.1 GB           │ │
│  │  774M          │   1.5 GB   │     900 MB      │    ~2.4 GB           │ │
│  │  1.5B          │   3.0 GB   │     1.8 GB      │    ~4.8 GB           │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  TRAINING (FP32, batch_size=32)                                            │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │  Model Size    │  Weights   │  Gradients  │  Optimizer  │  Total     │ │
│  │────────────────┼────────────┼─────────────┼─────────────┼────────────│ │
│  │  50M           │   200 MB   │    200 MB   │    400 MB   │  ~1-2 GB   │ │
│  │  124M          │   500 MB   │    500 MB   │    1.0 GB   │  ~3-4 GB   │ │
│  │  350M          │   1.4 GB   │    1.4 GB   │    2.8 GB   │  ~8-10 GB  │ │
│  │  774M          │   3.0 GB   │    3.0 GB   │    6.0 GB   │  ~16-20 GB │ │
│  │  1.5B          │   6.0 GB   │    6.0 GB   │   12.0 GB   │  ~35-40 GB │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  Notes:                                                                     │
│  • Optimizer state = 2× weights for Adam (m + v)                           │
│  • Activations add ~20-50% overhead depending on sequence length           │
│  • Gradient checkpointing can reduce activation memory by ~60%             │
│  • MLX unified memory allows model + data to exceed "GPU memory"           │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Model Scaling Visualization

```
                              GPT-2 FAMILY SCALING

   Parameters
       │
  1.5B ┤                                                          ████████
       │                                                          ████████
       │                                                          ████████
  1.0B ┤                                                          ████████
       │                                            ██████        ████████
 774M  ┤                                            ██████        ████████
       │                                            ██████        ████████
       │                                            ██████        ████████
 500M  ┤                                            ██████        ████████
       │                              ██████        ██████        ████████
 350M  ┤                              ██████        ██████        ████████
       │                              ██████        ██████        ████████
       │                ██████        ██████        ██████        ████████
 124M  ┤                ██████        ██████        ██████        ████████
       │  ██████        ██████        ██████        ██████        ████████
  50M  ┤  ██████        ██████        ██████        ██████        ████████
       │  ██████        ██████        ██████        ██████        ████████
       └──────────┴────────────┴────────────┴────────────┴────────────────
                small-50m    gpt2      gpt2-medium   gpt2-large    gpt2-xl

                               Layers:   6       12         24          36         48
                               Heads:    6       12         16          20         25
                               d_model: 384     768       1024        1280       1600
```

---

## 9. Code Structure Reference

```
┌────────────────────────────────────────────────────────────────────────────┐
│                           src/model/gpt.py                                  │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  @dataclass                                                                 │
│  class GPTConfig:                                                           │
│      n_layers: int = 6                                                      │
│      n_heads: int = 6                                                       │
│      n_embd: int = 384                                                      │
│      block_size: int = 512                                                  │
│      vocab_size: int = 50257                                                │
│      dropout: float = 0.1                                                   │
│      bias: bool = True                                                      │
│                                                                             │
│  class CausalSelfAttention(nn.Module):                                      │
│      def __init__(self, config):                                            │
│          self.c_attn = Linear(n_embd, 3*n_embd)   # QKV combined           │
│          self.c_proj = Linear(n_embd, n_embd)      # Output projection     │
│                                                                             │
│      def __call__(self, x):                                                 │
│          q, k, v = split(self.c_attn(x), 3)        # Split QKV             │
│          att = softmax(q @ k.T / sqrt(d_k) + mask) # Masked attention      │
│          return self.c_proj(att @ v)               # Output                 │
│                                                                             │
│  class MLP(nn.Module):                                                      │
│      def __init__(self, config):                                            │
│          self.c_fc = Linear(n_embd, 4*n_embd)      # Expand                │
│          self.c_proj = Linear(4*n_embd, n_embd)    # Project               │
│                                                                             │
│      def __call__(self, x):                                                 │
│          return self.c_proj(gelu(self.c_fc(x)))    # FFN                   │
│                                                                             │
│  class TransformerBlock(nn.Module):                                         │
│      def __call__(self, x):                                                 │
│          x = x + self.attn(self.ln_1(x))           # Pre-norm attention    │
│          x = x + self.mlp(self.ln_2(x))            # Pre-norm MLP          │
│          return x                                                           │
│                                                                             │
│  class GPT(nn.Module):                                                      │
│      def __init__(self, config):                                            │
│          self.wte = Embedding(vocab_size, n_embd)  # Token embeddings      │
│          self.wpe = Embedding(block_size, n_embd)  # Position embeddings   │
│          self.blocks = [TransformerBlock()] * n_layers                     │
│          self.ln_f = LayerNorm(n_embd)             # Final norm            │
│          self.lm_head = Linear(n_embd, vocab_size) # Output (tied w/ wte)  │
│                                                                             │
│      def __call__(self, idx, targets=None):                                 │
│          tok_emb = self.wte(idx)                                            │
│          pos_emb = self.wpe(positions)                                      │
│          x = tok_emb + pos_emb                                              │
│          for block in self.blocks:                                          │
│              x = block(x)                                                   │
│          logits = self.lm_head(self.ln_f(x))                               │
│          loss = cross_entropy(logits, targets) if targets else None       │
│          return logits, loss                                                │
│                                                                             │
│      def generate(self, idx, max_new_tokens, temperature, top_k):          │
│          for _ in range(max_new_tokens):                                    │
│              logits, _ = self(idx[:, -block_size:])                        │
│              probs = softmax(logits[:, -1, :] / temperature)               │
│              next_token = sample(probs, top_k)                              │
│              idx = concat(idx, next_token)                                  │
│          return idx                                                         │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 10. Key Formulas Summary

| Component | Formula | Dimensions |
|-----------|---------|------------|
| **Attention** | $\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$ | $(B,H,T,T) \times (B,H,T,d_k)$ |
| **Multi-Head** | $\text{MultiHead} = \text{Concat}(\text{head}_1,\ldots,\text{head}_h)W_O$ | $(B,T,D)$ |
| **FFN** | $\text{FFN}(x) = \text{GELU}(xW_1)W_2$ | $D \to 4D \to D$ |
| **Block** | $x = x + \text{Attn}(\text{LN}(x))$; $x = x + \text{FFN}(\text{LN}(x))$ | $(B,T,D)$ |
| **Loss** | $\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P(x_t \mid x_{<t})$ | scalar |

Where:
- $B$ = batch size
- $T$ = sequence length
- $D$ = embedding dimension (n_embd)
- $H$ = number of heads
- $d_k$ = head dimension = $D/H$
- $V$ = vocabulary size

---

## References

- Implementation: `src/model/gpt.py`
- Configs: `configs/small_50m.yaml`, `configs/gpt2_124m.yaml`
- Full tutorial: `TUTORIAL.md`
