# Module 1.6.3: Code World Models & Agent Engineering

**Duration:** 75 minutes | **Prerequisites:** Module 1.5.3 (RL Essentials), Module 1.5.4 (LLM Architecture), Modules 1.6.1-1.6.2

---

## The Intuitive Setup

**The problem in concrete terms:**

Standard code LLMs see this training data:
```python
def add(a, b):
    return a + b
```

They learn: "after `return`, tokens like `a + b` often follow." Pattern matching. No understanding of what `a + b` *does*.

Code World Models see this:
```python
# Line 1: def add(a, b):     → state: {a: 3, b: 5}
# Line 2:     return a + b   → state: {a: 3, b: 5, return: 8}
```

They learn: "when `a=3` and `b=5`, executing `a + b` produces `8`." **State transitions.** The model builds an internal execution simulator.

**Why this matters:** When generating code, CWM can mentally trace "if I write `x = y * 2`, and `y` is currently 7, then `x` becomes 14." It catches bugs before outputting them.

---

## Core Concepts

> **Load-bearing ideas you MUST internalize:**

- **World model = execution simulator.** The model predicts what happens when code runs, not just what code looks like.
- **Execution traces as training data.** 200M+ Python traces teach state transitions.
- **Vibe coding = human-guided prompting.** You prompt step-by-step, review each output.
- **Agentic engineering = autonomous development.** Model plans, implements, iterates without per-step guidance.
- **CISPO > PPO for agents.** Clips importance sampling weights instead of gradients—all tokens receive updates.
- **Agent-as-Verifier.** Deploy in sandbox, evaluate via tool interaction, not static tests.

---

## Part 1: What Are World Models for Code?

### The Execution Trace Concept

A world model learns to predict **program state after each line executes**.

**Training input (CWM format):**
```
Line 3: x = 5       → state: {x: 5}
Line 4: y = x + 2   → state: {x: 5, y: 7}
Line 5: x = y * 2   → state: {x: 14, y: 7}
```

The model learns two things:
1. **Given current state + next line → predict new state**
2. **Given desired state → generate code that produces it**

### Standard Code LLM vs. World Model

| Aspect | Standard Code LLM | Code World Model |
|--------|-------------------|------------------|
| Training data | Static code corpora | Code + execution traces |
| What it learns | Token co-occurrence patterns | State transitions |
| Reasoning | "This pattern often works" | "This line changes x to 14" |
| Verification | None (hope the tests pass) | Internal trace prediction |
| Failure mode | Plausible-looking wrong code | Traceable wrong predictions |

### Why This Architecture Works

**Concrete example:**

Standard LLM generates:
```python
def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n)  # Bug: should be n-1
```

The pattern "n * factorial(n)" looks plausible—it matches training data structure.

World model traces:
```
factorial(3):
  n=3, not 0, so return 3 * factorial(3)
  n=3, not 0, so return 3 * factorial(3)
  → infinite recursion detected
```

The internal simulator catches the bug before output.

---

## Part 2: CWM Architecture and Training

### Hard Numbers

| Specification | Value |
|---------------|-------|
| **Parameters** | 32B (dense) |
| **Architecture** | Decoder-only transformer |
| **Layers** | 64 |
| **Context** | 131K tokens |
| **Attention** | Alternating local (8K) / global (131K), 3:1 ratio |

### Four-Stage Training Pipeline

| Stage | Tokens | Context | Focus |
|-------|--------|---------|-------|
| **1. Pre-training** | 8 trillion | 8K | Code + English web/STEM |
| **2. Mid-training** | 5 trillion | 131K | World modeling data |
| **3. SFT** | 100 billion | 32K | Instruction following |
| **4. RL** | 172 billion | 131K | Agentic tasks, up to 128 turns |

### World Modeling Data Sources

| Data Type | Volume |
|-----------|--------|
| Python execution traces | 200+ million functions |
| Agentic SWE trajectories | 3 million multi-step |
| Docker images | 30,000+ executable |
| Repositories | 3,150 |

**What an execution trace contains:**
- Line-level variable state changes
- Local variable → value mappings
- Return value predictions
- Compact JSON-like tokenized format

### Benchmark Results

| Benchmark | CWM Score | Notes |
|-----------|-----------|-------|
| **SWE-bench Verified** | 65.8% | With test-time scaling |
| **SWE-bench Verified** | 53.9% | Without test-time scaling |
| **LiveCodeBench v5** | 68.6% | Pass@1 |
| **Math-500** | 96.6% | Pass@1 |
| **AIME 2024** | 76.0% | Pass@1 |

> **Core Concept:** Test-time scaling (letting the model think longer) improves SWE-bench from 53.9% to 65.8%—a 22% relative gain.

---

## Part 3: Vibe Coding vs. Agentic Engineering

### Definitions

| Paradigm | What It Means | Human Role |
|----------|---------------|------------|
| **Vibe Coding** | Human prompts model iteratively: "Now add error handling," "Fix that edge case," "Refactor this function" | High—guides each step |
| **Agentic Engineering** | Human specifies goal: "Build a REST API for user management." Model plans, implements, tests, iterates autonomously | Low—reviews final output |

### The Shift in Workflow

**Vibe Coding Session:**
```
Human: Write a function to parse JSON
Model: [outputs function]
Human: Add error handling for malformed JSON
Model: [adds try/except]
Human: Also handle the case where the file doesn't exist
Model: [adds file check]
Human: Now write tests
Model: [writes tests]
```

**Agentic Engineering Session:**
```
Human: Build a JSON parsing module with error handling and tests
Model:
  [Plans: 1. Core parser, 2. Error handling, 3. Tests]
  [Implements parser]
  [Adds error handling]
  [Writes tests]
  [Runs tests]
  [Fixes failing test]
  [Submits final code]
```

### Why Agentic Engineering Is Harder

| Challenge | Why It's Hard |
|-----------|---------------|
| **Planning** | Must decompose vague goals into concrete steps |
| **Error recovery** | No human to say "that's wrong, try again" |
| **Long-horizon credit** | Reward only at end—which step caused success? |
| **Tool coordination** | Bash, edit, create, git—must use correctly |
| **State tracking** | Remember what's been done across 100+ turns |

---

## Part 4: GLM-5 Architecture

### Hard Numbers

| Specification | Value |
|---------------|-------|
| **Total Parameters** | 744B |
| **Active Parameters** | 40B (MoE) |
| **Experts** | 256 |
| **Layers** | 80 |
| **Context** | 200K tokens |
| **Pre-training tokens** | 27 trillion |
| **Mid-training tokens** | 1.5 trillion |
| **Total training** | 28.5 trillion tokens |

### DeepSeek Sparse Attention (DSA)

**Background: Dense vs Sparse Attention**

From Module 1.5.4, you know standard attention computes:
```
Attention = softmax(Q @ K^T / sqrt(d_k)) @ V
```

This is **dense attention**: every token attends to every other token. For 200K context:
- Q @ K^T produces a 200K × 200K matrix = 40 billion attention scores
- Most of these scores are near-zero after softmax (irrelevant tokens)
- You're computing and storing values that don't matter

**Sparse attention** skips the irrelevant computations:
- Only compute attention scores for token pairs that matter
- "Matter" can be defined by position (sliding window) or content (learned selection)

**Problem:** Standard attention is O(L²). At 200K context, this is prohibitive.

**DSA Solution:** Dynamic token selection based on content importance, not fixed patterns like sliding windows.

How DSA differs from simpler sparse methods:

| Method | Selection Mechanism | Problem |
|--------|---------------------|---------|
| Sliding Window | Fixed positions (nearby tokens only) | Misses long-range dependencies |
| Strided Pattern | Fixed stride (every Nth token) | Arbitrary, misses relevant tokens |
| **DSA** | **Content-based** (learned which tokens matter) | Minimal—adapts to what's actually relevant |

| Property | Value |
|----------|-------|
| Computation reduction | 1.5-2x for long sequences |
| Redundant attention entries eliminated | ~90% |
| Information preservation | Lossless |
| Adaptation budget | 20B tokens (vs 943.7B for DeepSeek-V3.2) |

### Multi-Token Prediction (MTP)

Traditional issue: 3 MTP layers for 3-token prediction = 3x memory.

GLM-5 innovation: Parameter sharing across 3 MTP layers.
- Memory stays constant
- Speculative decoding acceptance: 2.55 → 2.76 tokens

### Asynchronous RL Infrastructure

| Feature | Capability |
|---------|------------|
| Concurrent rollouts | 1,000+ |
| Weight sync | Every K gradient updates |
| Decoupled design | Training and inference on separate devices |

### Benchmark Results

| Benchmark | GLM-5 Result |
|-----------|--------------|
| **Intelligence Index v4.0** | 50 (first open model to achieve) |
| **Vending-Bench 2** | $4,432 final balance |
| **LMArena Text Arena** | #1 open model |
| **LMArena Code Arena** | #1 open model |

---

## Part 5: Agent Post-Training (MiniMax M2.1)

### The CISPO Algorithm

**Why PPO fails for agents:**

PPO clips gradients when the importance sampling ratio exceeds [1-ε, 1+ε]. This permanently filters out tokens.

**Problem observed:** Discourse tokens like "wait" and reasoning markers consistently get clipped. The model stops learning to think out loud.

**CISPO (Clipped Importance Sampling Policy Optimization):**
- Clips importance sampling **weights** instead of gradient **magnitudes**
- All tokens receive gradients
- Variance controlled without excluding tokens

### Critical Technical Discovery

**FP32 precision required in the LLM prediction head.**

Without FP32 in the final layer:
- Training and inference produce different logits
- RL training fails to converge
- Policies oscillate instead of improving

### MiniMax M2.1 Architecture

| Specification | Value |
|---------------|-------|
| Architecture | MoE |
| Total Parameters | ~230B |
| Active Parameters | ~10B |
| Activation ratio | ~4% |

### Agent Data Synthesis Strategies

MiniMax uses three complementary approaches:

**1. SWE Scaling (Real Data):**
| Metric | Value |
|--------|-------|
| Runnable GitHub PRs | 10,000+ |
| Programming languages | 10+ |
| Generated tasks | 140,000+ |

**2. AppDev (Expert-Driven):**
- Expert-in-the-loop for frontend, backend, mobile
- Agent-as-Verifier: deploy in sandbox, evaluate via tool interaction
- Heuristic distillation: omit system prompts to bake expert defaults into model

**3. WebExplorer (Synthetic Long-Horizon):**
- Two-step: exploration → evolution
- Average turns pushed from 7.9 to 9.9 per problem

### MiniMax M2.1 Benchmarks

| Benchmark | Score |
|-----------|-------|
| SWE-bench Verified | 74.0 |
| SWE-bench Multilingual | 72.5 |
| VIBE Average | 88.6 |
| MMLU-Pro | 88.0 |
| GPQA-D | 83.0 |

---

## Part 6: Agent Training Infrastructure

### Token-in-Token-out (TITO)

**Problem:** In async RL, different policy versions generate rollouts. When training, the current policy might tokenize differently than the rollout policy.

**TITO Solution:**
- Preserve exact tokenization from rollout policy
- Pass decoded-token stream directly
- Eliminate re-tokenization mismatches

### Double-Sided Importance Sampling

```
f(x; ε_l, ε_h) = {x if 1-ε_l < x < 1+ε_h; 0 otherwise}
```

Samples discarded if policy version is too stale (measured by weight difference w' - w₀ > τ).

### Noise Filtering

Agent environments are noisy—network timeouts, sandbox failures, tool errors.

**Filters:**
- Environment failure-induced samples excluded
- Group padding when valid samples exceed 50% threshold
- DP-aware routing for KV cache locality

---

## Part 7: Verifiable Environments

### The Scale of Agent Training Environments

| Metric | Value |
|--------|-------|
| Verifiable environments | 10,000+ |
| Programming languages | 9 (Python, Java, Go, C, C++, JS, TS, PHP, Ruby) |
| Docker accuracy | >90% |
| Maximum turns trained | 128 |

### What Makes an Environment Verifiable

1. **Deterministic execution:** Same code → same result
2. **Automated testing:** Hidden tests verify correctness
3. **Sandbox isolation:** Failures don't affect other runs
4. **Reward computation:** Binary or graded success signal

### Agent-as-Verifier

Instead of static test suites:
1. Deploy the agent's code in a sandbox
2. Interact with it via tools (curl, browser, CLI)
3. Evaluate behavior, not just outputs
4. Generate reward from interaction success

---

## Connection to Prime Intellect

### Direct Mappings

| Module Concept | Prime Intellect Component |
|----------------|---------------------------|
| Execution traces | Sandbox environment logging |
| Agent RL training | prime-rl infrastructure |
| Verifiable environments | prime-rl verifiers |
| Async RL | Distributed worker architecture |
| GRPO variants | Policy optimization in prime-rl |

### Why This Matters for Distributed Training

Agent training requires:
- **Massive parallelism:** 1,000+ concurrent rollouts
- **Environment diversity:** 10,000+ unique tasks
- **Long horizons:** 128+ turn interactions
- **Noisy rewards:** Environment failures, partial successes

These are exactly the challenges distributed training addresses:
- Workers execute rollouts in parallel
- Coordinator aggregates experiences
- Async communication tolerates latency
- Robust to individual worker failures

---

## Summary

| Concept | Key Insight |
|---------|-------------|
| **World model** | Predicts state transitions, not token patterns |
| **CWM training** | 8T pre-train → 5T traces → 100B SFT → 172B RL |
| **Vibe coding** | Human guides each step |
| **Agentic engineering** | Model plans and executes autonomously |
| **DSA** | 1.5-2x speedup, 90% attention entries eliminated |
| **CISPO** | Clips importance weights, preserves all tokens |
| **FP32 prediction head** | Required for RL stability |
| **Agent-as-Verifier** | Evaluate via interaction, not static tests |

### The Pattern to Remember

1. **World models enable reasoning about code correctness**—not just pattern completion
2. **Agentic engineering requires long-horizon RL**—128+ turn training
3. **PPO breaks for agents; CISPO preserves all tokens**
4. **Precision matters: FP32 in the head**—or RL won't converge
5. **Data diversity beats volume**—real PRs + expert + synthetic

**You're now ready for Module 1 (Centralized Training Bottleneck)** with deep understanding of what modern training produces and why distributed approaches matter.

---

## Sources

**Code World Models:**
- "CWM: An Open-Weights LLM for Research on Code Generation with World Models"
- Meta FAIR, arXiv:2510.02387, September 2025

**GLM-5:**
- "GLM-5: from Vibe Coding to Agentic Engineering"
- GLM-5-Team, arXiv:2602.15763, February 2026

**MiniMax M2.1:**
- "Post-Training Experience and Insights for Agent Models"
- MiniMax, minimax.io, February 2026

---

*Module Version: 1.0 | Last Updated: February 2026*
