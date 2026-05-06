# Module 1.5.4: LLM Architecture & Inference

**Duration:** 60 minutes | **Prerequisites:** Module 1.5.1

---

## Core Concepts

> This module deconstructs the architecture of modern Large Language Models (LLMs) and explains how inference works at the mechanical level. Before you can understand INTELLECT-1's 10B dense architecture, INTELLECT-3's Mixture-of-Experts design, or why distributed inference requires sophisticated coordination, you must first master what's actually happening inside these models.

**What you'll learn:**
- The decoder-only transformer architecture that powers all modern LLMs
- How self-attention allows tokens to communicate with each other
- Why KV caching is essential for efficient generation
- How Mixture-of-Experts (MoE) achieves more capacity with less compute
- The inference optimizations (vLLM, continuous batching) that enable production deployment

---

## Section 1: Transformer Decoder Architecture

Modern LLMs are **decoder-only transformers**. Unlike the original 2017 transformer (which had both encoder and decoder), models like GPT, Llama, and INTELLECT use only the decoder stack.

### The Layer Stack

A decoder-only transformer is a stack of identical layers. Each layer transforms its input representation, and the output of one layer becomes the input to the next.

```
Input Tokens
    |
    v
Token Embeddings + Position Embeddings
    |
    v
+-------------------+
|     Layer 1       |
| +--------------+  |
| | Self-Attn    |<-+ (residual connection)
| +--------------+  |
| +--------------+  |
| | FFN          |<-+ (residual connection)
| +--------------+  |
+-------------------+
    |
    v
... (repeat N layers)
    |
    v
+-------------------+
|    Layer N        |
+-------------------+
    |
    v
Final Layer Norm
    |
    v
Output Projection (vocab_size logits)
```

### Layer Count by Model Size

| Model | Parameters | Layers | Hidden Dim (d_model) |
|-------|------------|--------|----------------------|
| Llama 3 8B | 8B | 32 | 4,096 |
| Llama 3 10B | 10B | 42 | 4,096 |
| INTELLECT-1 | 10B | ~42 | 4,096 |
| Llama 3 70B | 70B | 80 | 8,192 |

### Two Sub-Layers Per Layer

Each layer contains exactly two sub-layers:

1. **Self-Attention**: Allows each token position to gather information from all previous positions (and itself). This is where tokens "communicate."

2. **Feed-Forward Network (FFN)**: Processes each position independently through a wider hidden layer. This is where most parameters live and where the model "thinks."

**Residual connections** wrap around each sub-layer: the input is added to the output. This allows gradients to flow directly through the network and enables training of very deep models.

**Layer normalization** (specifically **RMSNorm** in modern models like Llama) normalizes activations before each sub-layer. RMSNorm is cheaper than LayerNorm—it only normalizes by root-mean-square, skipping the mean subtraction.

**Analogy:** Think of each layer as a committee meeting. Self-attention is the "discussion phase" where everyone shares relevant information. FFN is the "individual processing phase" where each participant processes what they heard. The residual connection is like keeping your original notes and adding the meeting's insights on top.

---

## Section 2: Self-Attention Mechanism

Self-attention is the mechanism that lets each token "look at" all other tokens (in decoder models, specifically all *previous* tokens due to causal masking).

### The QKV Framework

For each token position, we compute three vectors:

- **Query (Q)**: "What am I looking for?"
- **Key (K)**: "What information do I contain that others might want?"
- **Value (V)**: "What do I contribute when someone attends to me?"

These are computed via learned linear projections:

```
Q = X @ W_Q    # [seq_len, d_model] @ [d_model, d_k] = [seq_len, d_k]
K = X @ W_K    # [seq_len, d_model] @ [d_model, d_k] = [seq_len, d_k]
V = X @ W_V    # [seq_len, d_model] @ [d_model, d_v] = [seq_len, d_v]
```

### The Attention Formula

```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Where:
- Q @ K^T: [seq_len, d_k] @ [d_k, seq_len] = [seq_len, seq_len]
- This gives attention scores: how much each position attends to each other position
- sqrt(d_k) scaling prevents softmax saturation for large d_k
- softmax normalizes so attention weights sum to 1 per row
- Multiply by V to get weighted combination of values
```

### Why sqrt(d_k) Scaling?

When d_k is large (e.g., 128), dot products between Q and K vectors can become very large in magnitude. Large inputs to softmax push outputs toward 0 and 1 (saturation), causing vanishing gradients. Dividing by sqrt(d_k) keeps the variance of the dot products roughly constant regardless of dimension.

### Causal Masking

In decoder models, position i can only attend to positions 0 through i (not future positions). This is enforced by setting attention scores to -infinity for future positions before softmax:

```
Causal mask (for seq_len=4):
[  0, -inf, -inf, -inf ]
[  0,    0, -inf, -inf ]
[  0,    0,    0, -inf ]
[  0,    0,    0,    0 ]
```

After softmax, -infinity becomes 0 attention weight.

**Analogy:** Each token asks "which previous words are relevant to predicting what comes next?" It computes compatibility scores with all previous tokens, normalizes them to a probability distribution, then takes a weighted average of their values.

---

## Section 3: Multi-Head Attention (MHA)

Instead of computing one attention function, we compute **H parallel attention heads**, each with different learned projections.

### Why Multiple Heads?

A single attention head learns one "type" of relationship. Multiple heads can learn different types simultaneously:
- Head 1 might learn syntactic relationships (subject-verb agreement)
- Head 2 might learn semantic relationships (concept similarity)
- Head 3 might learn positional patterns (nearby words)

### Dimension Partitioning

The total hidden dimension d_model is split across heads:

```
d_model = H * d_k

Example (Llama 3 10B):
- d_model = 4,096
- H = 32 heads
- d_k = 4,096 / 32 = 128 per head
```

Each head operates on 128 dimensions. After all heads compute their outputs independently, we concatenate and project back:

```
head_i = Attention(Q_i, K_i, V_i)           # [seq_len, d_k]
concat = [head_1 | head_2 | ... | head_H]   # [seq_len, d_model]
output = concat @ W_O                        # [seq_len, d_model]
```

### MHA Hard Numbers

| Parameter | Typical Value | Example |
|-----------|---------------|---------|
| Number of heads (H) | 32-128 | 32 for Llama 10B |
| Head dimension (d_k) | 64-128 | 128 for Llama |
| Total QKV params per layer | 3 * d_model^2 | 3 * 4096^2 = 50M |
| Output projection params | d_model^2 | 4096^2 = 16.7M |

**Analogy:** Multi-head attention is like having multiple parallel conversations in a meeting, each focused on a different topic. At the end, a secretary (W_O) synthesizes all conversations into a single summary.

---

## Section 4: Grouped-Query Attention (GQA)

Standard MHA has a memory problem during inference: the **KV cache** (explained in Section 8) stores K and V vectors for every head at every position. This grows linearly with sequence length and number of heads.

### The GQA Solution

**Grouped-Query Attention (GQA)** uses fewer Key and Value heads than Query heads:

```
Standard MHA:
- H query heads, H key heads, H value heads
- Each query head has its own K and V

GQA:
- H query heads, G key heads, G value heads (G < H)
- Multiple query heads share the same K and V
```

### GQA Ratios

| Configuration | Query Heads | KV Heads | Ratio | KV Cache Reduction |
|---------------|-------------|----------|-------|-------------------|
| MHA | 32 | 32 | 1:1 | Baseline |
| GQA (Llama 3) | 32 | 8 | 4:1 | 4x smaller |
| MQA | 32 | 1 | 32:1 | 32x smaller |

**Llama 3 10B uses GQA 4:1**: 32 query heads share 8 KV heads (every 4 query heads share 1 KV head).

### Quality vs Memory Trade-off

GQA introduces minimal quality loss—the query heads can still specialize in different patterns, they just share the same key-value representations. The memory savings during inference are substantial:

```
KV cache memory reduction:
- MHA with 32 heads: 32 * d_k * 2 (K and V) = 32 * 128 * 2 = 8,192 values per position per layer
- GQA with 8 KV heads: 8 * 128 * 2 = 2,048 values per position per layer
- 4x reduction in KV cache memory
```

---

## Section 5: Feed-Forward Network (FFN)

The FFN is a two-layer neural network applied independently to each position:

```
FFN(x) = W_2 @ activation(W_1 @ x)

Dimensions:
- x: [d_model]          e.g., 4,096
- W_1: [d_model, d_ff]  e.g., 4,096 -> 14,336
- W_2: [d_ff, d_model]  e.g., 14,336 -> 4,096
```

### Expansion Ratio

d_ff is typically 3.5-4x larger than d_model. This "expansion" into a higher-dimensional space allows richer transformations:

| Model | d_model | d_ff | Ratio |
|-------|---------|------|-------|
| Llama 3 | 4,096 | 14,336 | 3.5x |
| GPT-3 | 12,288 | 49,152 | 4x |

### SwiGLU Activation (Modern Standard)

Modern models like Llama use **SwiGLU** instead of simple GELU:

```
SwiGLU(x) = (x @ W_gate) * sigmoid(x @ W_up)
output = SwiGLU(x) @ W_down

Where:
- W_gate: [d_model, d_ff]
- W_up: [d_model, d_ff]
- W_down: [d_ff, d_model]
```

SwiGLU adds a gating mechanism: the sigmoid controls how much of each dimension passes through. This improves training stability and final quality but requires an additional parameter matrix (3 matrices instead of 2).

### FFN Parameter Count

The FFN contains the majority of a transformer's parameters:

```
Standard FFN: 2 * d_model * d_ff = 2 * 4,096 * 14,336 = 117M params per layer
SwiGLU FFN:   3 * d_model * d_ff = 3 * 4,096 * 14,336 = 176M params per layer

For 42 layers: 176M * 42 = 7.4B parameters in FFN alone
Attention: ~67M params per layer * 42 = 2.8B parameters
```

**Analogy:** If attention is the "communication" phase, FFN is the "thinking" phase. Each position independently processes everything it learned from attention through a much wider hidden layer, then compresses back down.

---

## Section 6: Context Length and Position Embeddings

### Context Length

**Context length** is the maximum number of tokens the model can process in a single forward pass.

| Model | Context Length |
|-------|----------------|
| INTELLECT-1 | 8,192 tokens |
| Llama 3 8B | 8,192 tokens |
| INTELLECT-3 RL | 65,536 tokens |
| GPT-4 Turbo | 128,000 tokens |
| Claude 3 | 200,000 tokens |

### Position Embeddings

Transformers have no inherent notion of position—attention is permutation-invariant. **Position embeddings** inject positional information.

**RoPE (Rotary Position Embedding)** is the modern standard (used in Llama, INTELLECT):

- Encodes position via rotation matrices applied to Q and K
- Relative positions encoded in the angle between rotated vectors
- Allows extrapolation beyond training context length (with some degradation)

```
RoPE intuition:
- Each position rotates the embedding by a position-dependent angle
- When Q and K interact via dot product, only relative position matters
- Position 5 attending to position 3 = same relationship as position 100 to 98
```

### Attention Complexity

Attention has **O(n^2)** complexity in sequence length:

- Computing Q @ K^T requires comparing every pair of positions
- For 8,192 tokens: 67 million attention score computations per head per layer

This quadratic scaling is why long context is expensive and why various sparse attention methods exist for very long sequences.

---

## Section 7: Autoregressive Generation

LLMs generate text **one token at a time** through autoregressive sampling:

```
Step 1: "The cat" -> Model -> Predict next token -> "sat"
Step 2: "The cat sat" -> Model -> Predict next token -> "on"
Step 3: "The cat sat on" -> Model -> Predict next token -> "the"
Step 4: "The cat sat on the" -> Model -> Predict next token -> "mat"
...
```

### The Generation Loop

1. **Encode prompt**: Run full forward pass on all prompt tokens
2. **Sample**: Take logits from final position, apply temperature/top-p, sample token
3. **Append**: Add new token to sequence
4. **Repeat**: Run forward pass on extended sequence, sample next token
5. **Terminate**: Stop when EOS token sampled or max length reached

### Why It's Expensive

Each new token requires attending to ALL previous tokens. For a 1,000 token generation after a 1,000 token prompt:

```
Token 1: Attend to 1,000 positions
Token 2: Attend to 1,001 positions
...
Token 1000: Attend to 1,999 positions

Total attention computations: 1,000 + 1,001 + ... + 1,999 = ~1.5 million per head per layer
```

This is where KV caching becomes essential.

**Analogy:** Writing one word at a time while re-reading everything you've written before each new word. Without optimization, this gets slower and slower as you write more.

---

## Section 8: KV Cache (Critical for Inference)

The **KV cache** is the single most important optimization for LLM inference.

### The Problem

Without caching, generating token n requires:
1. Computing Q, K, V for ALL n tokens
2. Computing attention for ALL n tokens
3. Running FFN for ALL n tokens

Most of this is redundant—tokens 1 through n-1 haven't changed!

### The Solution

Store K and V vectors for all previous tokens. For each new token:
1. Compute only Q, K, V for the NEW token
2. Look up cached K, V for all previous tokens
3. Compute attention for new token only
4. Append new K, V to cache

```
Generation step n:
- Compute: Q_n, K_n, V_n (for new token only)
- Retrieve: K_1...K_{n-1}, V_1...V_{n-1} (from cache)
- Attention: Attend new Q_n to all K's, aggregate all V's
- Store: Add K_n, V_n to cache
```

### Speedup Analysis

```
Without KV cache (naive):
- Step n processes n tokens
- Total for N tokens: 1 + 2 + 3 + ... + N = O(N^2)

With KV cache:
- Step n processes 1 token (constant work for FFN)
- Attention: O(n) to attend to cached keys
- Total for N tokens: O(N^2) for attention, O(N) for everything else
```

The per-step work drops from O(n) to O(1) for most operations.

### KV Cache Memory Cost

```
KV Cache Size = batch_size * seq_len * num_layers * 2 * num_kv_heads * head_dim * dtype_bytes

Example (Llama 3 10B-like, bf16, 8K context):
= 1 * 8,192 * 42 * 2 * 8 * 128 * 2 bytes
= 1 * 8,192 * 42 * 2 * 8 * 128 * 2
= 1.4 GB per sequence

For batch size 32:
= 32 * 1.4 GB = 44.8 GB just for KV cache
```

This memory cost is why GQA (fewer KV heads) is so valuable for inference.

---

## Section 9: Mixture of Experts (MoE)

**Mixture of Experts** is an architecture that scales model capacity without proportionally scaling compute.

### The Core Idea

Instead of one large FFN, have multiple **expert** FFN modules and a **router** that selects which experts to use for each token:

```
Input token embedding x
         |
         v
    +--------+
    | Router |  -> Computes score for each expert
    +--------+
         |
         v
    Top-K selection (e.g., K=2)
         |
    +---------+---------+
    |         |         |
    v         v         v
Expert 1   Expert 2   Expert 64
(selected) (selected) (not used)
    |         |
    v         v
weight_1 * output_1 + weight_2 * output_2
         |
         v
    Final output
```

### INTELLECT-3 Specifications

| Parameter | Value |
|-----------|-------|
| Total parameters | 106B |
| Active parameters per token | 12B |
| Number of experts | 64 |
| Experts active per token | 2 |
| Context length (RL) | 65,536 |

**8.8x more capacity** than a dense 12B model, but same compute cost during inference.

### Router Mechanism

The router is a learned linear projection:

```
router_scores = x @ W_router           # [d_model] @ [d_model, num_experts] = [num_experts]
router_probs = softmax(router_scores)  # Probability distribution over experts
top_k_experts = argmax(router_probs, k=2)  # Select top 2
```

Each selected expert processes the token, and outputs are combined using router probabilities as weights.

### Load Balancing

Without intervention, routing can collapse—a few experts handle all tokens while others are never used. A **load balancing loss** is added during training to encourage uniform expert utilization:

```
L_balance = num_experts * sum(fraction_tokens_to_expert * mean_routing_prob_to_expert)
```

This loss penalizes situations where one expert receives disproportionate traffic.

---

## Section 10: Inference Optimization (vLLM, Continuous Batching)

Production LLM serving requires sophisticated optimization beyond basic KV caching.

### Continuous Batching

**Problem with naive batching:** If batch contains sequences of different lengths, you wait for the longest one to finish. Short sequences waste GPU cycles waiting.

**Continuous batching** (also called "iteration-level batching"):
- Don't wait for all sequences to finish
- When one sequence completes, immediately insert a new request
- Each iteration processes whatever sequences are currently active

```
Naive batching:
|---Seq A (100 tokens)---|
|---Seq B (50 tokens)----| IDLE WAITING |
|---Seq C (30 tokens)----| IDLE WAITING |

Continuous batching:
|---Seq A (100 tokens)---|
|---Seq B---|-Seq D-|-Seq F--|
|--Seq C-|--Seq E--|--Seq G--|
```

Result: 2-3x higher throughput in production.

### PagedAttention (vLLM)

**Problem:** KV cache memory is allocated contiguously per sequence. Variable-length sequences cause fragmentation—GPU memory is wasted on gaps.

**PagedAttention** treats KV cache like virtual memory:
- Divide KV cache into fixed-size "pages" (blocks)
- Allocate pages on-demand as sequences grow
- Pages can be non-contiguous in physical memory
- Page table maps logical to physical locations

```
Traditional: |--Seq A KV cache (contiguous)--|---gap---|--Seq B KV cache--|
PagedAttention: |Page1|Page2|Page3|Page4|Page5|Page6| <- Pages allocated dynamically
                  A     B     A     A     B     B       <- Interleaved ownership
```

**vLLM** implements PagedAttention and achieves near-zero memory waste, enabling ~4x larger batches.

### Speculative Decoding

**Problem:** Autoregressive generation is memory-bound—GPU compute is underutilized waiting for memory transfers.

**Speculative decoding**:
1. Small "draft" model generates K tokens quickly (e.g., K=4)
2. Large "target" model verifies all K tokens in parallel
3. Accept tokens where draft matches target distribution
4. If mismatch, reject from that point and resample

```
Draft model: "The quick brown fox"  (generates 4 tokens fast)
Target model: Verify all 4 in one forward pass
- "The" -> Accept
- "quick" -> Accept
- "brown" -> Accept
- "fox" -> Reject (target wanted "dog")
Resample from target at position 4
```

Speedup: 2-3x when draft model frequently matches target.

---

## Section 11: Hard Numbers Reference Table

| Component | Specification | Example Model |
|-----------|---------------|---------------|
| Layers | 32-80 | 42 for ~10B |
| Hidden dim (d_model) | 4,096-8,192 | 4,096 for 10B |
| Attention heads (Query) | 32-64 | 32 for Llama 10B |
| Attention heads (KV) | 8-32 | 8 for GQA 4:1 |
| Head dimension (d_k) | 64-128 | 128 typical |
| FFN hidden dim (d_ff) | 3.5-4x d_model | 14,336 for d=4,096 |
| Context length | 8,192-131,072 | Model dependent |
| Attention complexity | O(n^2) | Quadratic in seq_len |
| KV cache per layer | ~16 MB per 1K tokens | bf16, 8 KV heads, d_k=128 |
| MoE total params | 106B | INTELLECT-3 |
| MoE active params | 12B | INTELLECT-3 |
| MoE experts (total/active) | 64 / 2 | INTELLECT-3 |
| vLLM throughput gain | ~4x | vs. naive serving |
| Speculative decoding speedup | 2-3x | Draft model dependent |

---

## Section 12: Connection to Prime Intellect

Understanding LLM architecture and inference is essential for grasping Prime Intellect's technical contributions.

### INTELLECT Model Architectures

**INTELLECT-1 (10B Dense)**:
- Standard decoder-only transformer
- 42 layers, 4,096 hidden dim
- 8,192 context length
- GQA architecture for efficient inference
- Trained via DiLoCo across decentralized compute

**INTELLECT-3 (106B MoE)**:
- Mixture-of-Experts with 64 experts, 2 active per token
- 106B total parameters, 12B active per forward pass
- 65,536 context length for RL training
- More capacity than a dense 70B model at 10B compute cost

### Why This Matters for Distributed Systems

**KV cache and distributed inference**: When running inference across multiple GPUs, KV cache must be sharded or replicated. Understanding its structure (per-layer, per-head) enables intelligent partitioning.

**MoE and expert parallelism**: Different experts can run on different GPUs. The router determines which GPU handles each token—a natural fit for distributed inference.

**Continuous batching in prime-rl**: The vLLM framework (with PagedAttention and continuous batching) is used in prime-rl for distributed inference during RL training. Understanding these optimizations explains why prime-rl can efficiently generate rollouts at scale.

### What's Next

**Module 8 (INTELLECT Models Deep Dive)** will examine:
- Exact architectural choices in INTELLECT-1 and INTELLECT-3
- How these architectures interact with DiLoCo training
- Benchmark results and performance characteristics
- The path from 10B to 100B+ scale

You now have the foundational vocabulary—attention mechanisms, KV caching, MoE routing—needed to understand the specific innovations Prime Intellect has implemented.

---

## Summary

This module covered the mechanical reality of how LLMs work:

1. **Architecture**: Decoder-only transformer = stack of (attention + FFN) layers with residuals
2. **Attention**: QKV framework lets tokens gather information from all previous positions
3. **Multi-Head & GQA**: Multiple parallel attention heads; GQA reduces memory 4x with minimal quality loss
4. **FFN**: The "thinking" layer where most parameters live; SwiGLU is the modern activation
5. **Generation**: Autoregressive, one token at a time, requires attending to entire history
6. **KV Cache**: Essential optimization—store K, V for previous tokens instead of recomputing
7. **MoE**: More capacity without more compute; route tokens to subset of expert FFNs
8. **Inference Optimization**: Continuous batching, PagedAttention, speculative decoding for production throughput

These concepts are the foundation for understanding:
- Why distributed inference is challenging (KV cache coordination, MoE expert placement)
- How prime-rl achieves efficient RL training (vLLM-based generation)
- What makes INTELLECT-3's MoE architecture significant (8.8x capacity at constant compute)

**Next**: Module 8 applies these concepts to INTELLECT-1 and INTELLECT-3 specifically, examining their architectural choices, training procedures, and benchmark performance.
