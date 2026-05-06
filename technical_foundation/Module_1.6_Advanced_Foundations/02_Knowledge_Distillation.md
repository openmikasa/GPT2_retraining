# Module 1.6.2: Knowledge Distillation & Self-Improvement

**Duration:** 60 minutes | **Prerequisites:** Module 1.5.1 (Deep Learning Fundamentals), Module 1.5.3 (RL Essentials)

---

## The Intuitive Setup

**The problem in concrete terms:**

You want to train a 4B model to book travel like DeepSeek-671B does. DeepSeek succeeds because during training, it saw the full tool call sequences: `search_flights(LAX, JFK, 2024-03-15) → filter_by_price(<500) → book_flight(UA123)`.

Your 4B model will only see the final booking action at inference time. It won't know *why* DeepSeek searched, filtered, then booked.

**Standard distillation:** Train your model to match DeepSeek's final outputs. Problem: it doesn't learn the reasoning chain.

**Privileged information distillation:** Train your model on DeepSeek's successful trajectories (the tool calls), but teach it to produce correct bookings *without* seeing those tool calls at inference. The tool calls are "privileged"—available during training, hidden during deployment.

**Result:** Your 4B model learns to internalize the search→filter→book pattern, even though it never explicitly sees it at test time.

---

## Core Concepts

> **Load-bearing ideas you MUST internalize:**

- **Privileged Information (PI)** = Data available during training but not at inference. Example: tool call sequences the teacher used, but the student never sees at test time.
- **π-Distill** = Joint teacher-student training where both improve together. α = 0.5 is most robust.
- **OPSD** = On-policy self-distillation. The model generates its own trajectories and learns from the best ones.
- **Reverse KLD > Forward KLD** for generation. Prevents overestimating low-probability outputs.
- **Self-distillation eliminates the teacher-student dichotomy.** One model iteratively improves itself.
- **No CoT required.** You can distill from frontier models using only action trajectories.

---

## Part 1: Standard Knowledge Distillation

### The Classic Setup

```
Teacher Model (Large)
        │
        ▼ soft labels / logits
Student Model (Small)
```

**Why distill?**
- Large models are expensive to deploy
- Small models are fast but less capable
- Distillation transfers capability to smaller, deployable models

### Hard Labels vs Soft Labels

**Hard labels** = one-hot ground truth:
```
Correct answer: "Paris"
Hard label: [0, 0, 0, 1, 0, 0, ...]  ← only "Paris" gets 1
```

**Soft labels** = teacher's probability distribution:
```
Teacher output: [0.02, 0.01, 0.05, 0.85, 0.04, 0.03, ...]
                  Rome  London Berlin Paris Madrid Vienna

"Paris" gets 0.85, but "Berlin" gets 0.05, "Madrid" gets 0.04
```

The soft labels contain extra information: "Paris" is correct, but "Berlin" is more plausible than "Rome." The student learns this ranking, not just the answer.

### Standard Distillation Loss

```
L = α × L_hard(student, ground_truth) + (1-α) × L_soft(student, teacher_logits)

Where:
- L_hard = cross-entropy with one-hot labels
- L_soft = KL divergence between student and teacher distributions
- α = 0.5 typically (balance hard and soft supervision)
```

### The Problem with Standard Distillation

- Requires teacher inference at training time (expensive)
- Doesn't transfer reasoning, just final outputs
- Student doesn't learn *why* teacher succeeds

---

## Part 1.5: Forward vs Reverse KL Divergence

**This distinction is critical for understanding distillation.**

### KL Divergence Recap (from Module 1.5.3)

```
KL(P || Q) = Σ P(x) × log(P(x) / Q(x))
```

KL divergence is **not symmetric**: KL(P||Q) ≠ KL(Q||P)

### Forward KL: min KL(Teacher || Student)

**What it means:** For every output the teacher assigns high probability to, the student must also assign high probability.

**Behavior:** Student tries to cover all modes of the teacher distribution.

```
Teacher: [0.5, 0.5, 0.0, 0.0]  ← Two equally likely outputs
Student: [0.4, 0.4, 0.1, 0.1]  ← Must cover both, spreads mass

Forward KL penalizes: Student putting 0 probability where teacher has probability
Result: Student is "mode-covering" — spreads probability to cover all teacher modes
```

**Problem for generation:** Student assigns probability mass to implausible outputs just to "cover" low-probability teacher modes.

### Reverse KL: min KL(Student || Teacher)

**What it means:** For every output the student assigns high probability to, the teacher must also assign high probability.

**Behavior:** Student focuses on high-probability modes, ignores the rest.

```
Teacher: [0.5, 0.5, 0.0, 0.0]  ← Two equally likely outputs
Student: [0.9, 0.1, 0.0, 0.0]  ← Focuses on one mode, ignores the other

Reverse KL penalizes: Student putting probability where teacher has 0
Result: Student is "mode-seeking" — picks teacher's peaks, ignores tails
```

**Why reverse KL wins for generation:**
- LLM generation samples from the distribution
- Forward KL: Student might generate plausible-looking garbage (low-probability teacher modes)
- Reverse KL: Student only generates what teacher would actually output

### Concrete Example

```
Task: Generate a city name starting with "P"

Teacher distribution:
  Paris: 0.6
  Prague: 0.3
  Perth: 0.05
  Pyongyang: 0.03
  Pisa: 0.02

Forward KL student might learn:
  Paris: 0.4, Prague: 0.3, Perth: 0.1, Pyongyang: 0.1, Pisa: 0.1
  → Spreads mass to cover all options, overweights rare ones

Reverse KL student might learn:
  Paris: 0.7, Prague: 0.3, Perth: 0.0, Pyongyang: 0.0, Pisa: 0.0
  → Concentrates on teacher's actual high-probability outputs
```

For generation tasks, you want the reverse KL student—it produces what the teacher would actually say, not a spread that covers everything.

---

## Part 2: Privileged Information Distillation (PID)

### What Is Privileged Information?

> **Core Concept:** Privileged Information (PI) is auxiliary data available during training but not at inference. The teacher model uses PI to succeed; the student learns to match those successes without PI.

| PI Type | Description | Information Richness |
|---------|-------------|---------------------|
| **Tool Calls & Arguments** | Complete action sequences with parameters | Highest |
| **Tool Calls Only** | Function names without arguments | Medium |
| **Self-Generated Hints** | Model-summarized trajectories | Lowest |

**Example in Agentic Settings:**
- **During training (Privileged):** Full reasoning traces, intermediate steps, tool call sequences
- **At inference:** Only the final action trajectory is visible

### Why This Matters

Frontier models like DeepSeek-chat-v3.1 (671B) produce great results, but:
- Their reasoning traces are proprietary
- Collecting Chain-of-Thought (CoT) annotations is expensive
- You can only observe what they *do*, not what they *think*

**PID lets you distill from actions alone.**

---

## Part 3: The π-Distill Algorithm

### Core Objective

```
J_π-Distill(θ) = α × J_Teacher(θ) + (1-α) × J_Student(θ)
```

**How it works:**

1. **Teacher Objective (J_Teacher):**
   - Maximizes reward while staying close to student via reverse KL divergence
   - Prevents teacher from drifting too far from what student can learn

2. **Student Objective (J_Student):**
   - Learns from teacher trajectories via importance-weighted updates
   - Mimics teacher behavior without direct PI access

3. **α Parameter:**
   - α = 0: Student-only training
   - α = 0.5: Joint training (most robust)
   - α = 1: Teacher-only training

### Why α = 0.5 Wins

| α Value | Behavior | Risk |
|---------|----------|------|
| α = 0 | Student learns alone | Misses teacher guidance |
| α = 0.5 | **Balanced** | **Most robust** |
| α = 1 | Teacher dominates | Student can't follow |

**Results:** α = 0.5 is best in 7/16 scenarios, worst in only 1.

### Training Configuration

| Resource | Specification |
|----------|---------------|
| **Teacher Model** | DeepSeek-chat-v3.1 (671B) |
| **Student Models** | Qwen3-4B, Qwen3-8B, R1-Distill-Llama-8B |
| **GPUs** | 2× H100 |
| **Context Limit** | 25,000 tokens |
| **Policy Optimization** | GRPO (KL penalty removed) |

---

## Part 4: Hard Numbers - PID Results

### Travel Planner Benchmark

| Model | Method | Score | vs. Baseline |
|-------|--------|-------|--------------|
| Qwen3-8B | **π-Distill (α=1)** | **44.1% ± 2.16** | **+11.8%** |
| Qwen3-8B | SFT w/ CoT + RL | 32.3% ± 1.10 | Baseline |
| Qwen3-4B | π-Distill (α=0.5) | 33.8% ± 6.85 | - |

### τ-Bench Retail Benchmark

| Model | Method | Score | vs. Baseline |
|-------|--------|-------|--------------|
| Qwen3-8B | **π-Distill (α=0)** | **31.1% ± 0.73** | **+2.08%** |
| Qwen3-8B | SFT w/ CoT + RL | 29.1% ± 2.14 | Baseline |

### τ-Bench Airline (Out-of-Domain)

| Model | Method | Score | vs. Baseline |
|-------|--------|-------|--------------|
| Qwen3-8B | **OPSD** | **14.0% ± 5.66** | **+6.00%** |
| Qwen3-4B | π-Distill (α=1) | 12.0% ± 5.29 | - |

> **Core Concept:** π-Distill outperforms all baselines that lack access to frontier reasoning traces—without requiring Chain-of-Thought data.

---

## Part 5: On-Policy Self-Distillation (OPSD)

### When π-Distill Isn't Enough

For out-of-domain generalization, OPSD excels:

**How it works:**
1. Student samples trajectories on-policy (without PI)
2. Applies reverse KL penalty between student and PI-conditioned teacher
3. Trains via RL to minimize divergence while maximizing reward

**Key Insight:** On-policy means the model generates its own training data, reducing distribution shift.

### When to Use Each

| Scenario                       | Best Method     |
| ------------------------------ | --------------- |
| CoT available, in-domain       | SFT w/ CoT + RL |
| CoT unavailable, in-domain     | **π-Distill**   |
| CoT unavailable, out-of-domain | **OPSD**        |
| Scaling with model size        | Both improve    |

---

## Part 6: Self-Distillation Paradigms

Beyond PID, several self-distillation approaches enable models to improve without external teachers:

### Self-Distillation Through Time (SDTT)

**For discrete diffusion language models:**

```
Teacher (m steps) → Student (k steps), k << m
Iterate: 1024 → 512 → 256 → 128 → 64 → 32 → 16
```

**Hard Numbers:**
- **8x faster** than autoregressive models with KV caching
- **32+ tokens** generated simultaneously
- Scales to **860M parameters**
- 7 distillation rounds

### MiniLLM: Reverse KLD Approach

**Why Reverse KLD?**
- Forward KLD: Student overestimates low-probability regions
- **Reverse KLD:** Student focuses on high-probability teacher outputs

```
Standard:  min D_KL(Teacher || Student)  ← Student covers all teacher modes
Reverse:   min D_KL(Student || Teacher)  ← Student focuses on teacher peaks
```

**Results:**
- More precise instruction-following
- Lower exposure bias
- Superior long-text generation
- Scales 120M to 13B parameters

### Self-Distillation for Continual Learning

**Problem:** Catastrophic forgetting when learning new tasks

**Solution:** Model retains outputs from earlier training as regularization

**Advantage:** No external replay buffers or complex weight manipulation

---

## Part 7: The Step-by-Step Process

From practical distillation implementations:

### Phase 1: Rationale Extraction

Instead of training on:
```
Input: "What's 60 mph × 2 hours?"
Output: "120 miles"
```

Generate triplets:
```
Input: "What's 60 mph × 2 hours?"
Rationale: "Speed = 60 mph, Time = 2 hours. Distance = Speed × Time"
Output: "120 miles"
```

### Phase 2: Multi-Task Training

```
L = α × L_label + (1-α) × L_rationale
```

Student learns two tasks simultaneously:
1. **Label prediction** (standard cross-entropy)
2. **Rationale generation** (match teacher explanations)

**Results:**
- LLM-level performance with models **700x smaller**
- Required only **12.5% of training data**

---

## Comparison Table: Distillation Methods

| Method | Teacher Required | CoT Required | PI Required | Best For |
|--------|------------------|--------------|-------------|----------|
| Standard KD | Yes | No | No | Basic compression |
| SFT w/ CoT | Yes (implicit) | **Yes** | No | When traces available |
| **π-Distill** | Yes | **No** | Yes | Frontier model distillation |
| **OPSD** | Yes | **No** | Yes | OOD generalization |
| **Self-Distillation** | No | No | No | Iterative improvement |
| **MiniLLM** | Yes | No | No | Generation quality |

---

## Practical Implications

### For Practitioners

| Implication | Detail |
|-------------|--------|
| **Cost Reduction** | No need to collect/annotate Chain-of-Thought data |
| **Privacy** | Frontier model reasoning can remain proprietary |
| **Efficiency** | 2× H100 GPUs sufficient for 4B-8B student training |
| **Generalization** | OPSD transfers to out-of-domain tasks |

### Which Method to Choose

```
Do you have CoT traces from the teacher?
├── Yes → SFT w/ CoT + RL (industry standard)
└── No
    └── Do you need OOD generalization?
        ├── Yes → OPSD
        └── No → π-Distill (α = 0.5)
```

---

## Connection to Prime Intellect

Distillation techniques connect to distributed training scenarios:

| Prime Intellect Concept | Distillation Relevance |
|------------------------|------------------------|
| **Distributed training** | Distilling from central coordinator to edge workers |
| **prime-rl verifiers** | Teacher signal for policy improvement |
| **Sandbox environments** | Privileged information source (execution traces) |
| **Async RL** | On-policy vs. off-policy distribution shift |

### Potential Applications

1. **Federated distillation:** Workers distill from central model without sharing raw data
2. **Verifier-guided training:** Sandbox execution = privileged information
3. **Checkpoint interpolation:** Distillation between model versions during long runs

---

## Summary

| Concept | Key Insight |
|---------|-------------|
| **Privileged Information** | Data available at training but not inference |
| **π-Distill** | Joint teacher-student training, α = 0.5 most robust |
| **OPSD** | On-policy self-distillation for OOD generalization |
| **Reverse KLD** | Better than forward KLD for generation |
| **Self-distillation** | Model teaches itself, no external teacher needed |
| **No CoT required** | Action trajectories alone can transfer capability |

**The pattern to remember:**
1. Privileged information unlocks distillation without CoT
2. Joint training (α = 0.5) beats pure teacher or pure student objectives
3. On-policy methods generalize better to new domains
4. Self-distillation compounds gains through iteration

**Next:** Module 1.6.3 (Code World Models & Agent Engineering) - How models simulate code execution and the shift from human-guided to autonomous development.

---

## Sources

**Primary:**
- "Privileged Information Distillation for Language Models" (arXiv:2602.04942)
- Penaloza et al., ServiceNow + Mila Quebec, 2026

**Secondary:**
- "Beyond Autoregression: SDTT" (arXiv:2410.21035)
- "MiniLLM: On-Policy Distillation" (arXiv:2306.08543)
- "Self-Distillation Enables Continual Learning" (arXiv:2601.19897)

---

*Module Version: 1.0 | Last Updated: February 2026*
