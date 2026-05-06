# Module 1.5: Technical Foundations Syllabus

**Purpose:** Establish prerequisite knowledge before diving into Prime Intellect's innovations

**Total Duration:** ~4 hours | **Prerequisites:** Basic AI familiarity (knows what ML is)

---

## Why This Module Exists

> **Problem:** The Prime Intellect Master Course assumes knowledge that many learners don't have.

When Module 1 says "all-reduce is the bandwidth killer," you need to know:
- What all-reduce does
- What bandwidth means in distributed systems
- Why GPUs need to communicate

When Module 2 says "DiLoCo uses Nesterov SGD as the outer optimizer," you need to know:
- What an optimizer does
- What Nesterov momentum is
- How two-level optimization works

When Module 7 says "GRPO uses two-sided clipping with group-based advantage," you need to know:
- What policy gradient methods do
- What clipping prevents
- How advantage estimates work

**This module fills those gaps.**

---

## Core Concepts

> These are the load-bearing ideas you MUST internalize:

- **Gradients point toward increasing loss.** Optimization is moving in the opposite direction, scaled by learning rate.
- **Communication overhead kills distributed training.** All-reduce requires O(P) data transfer per step across all GPUs.
- **Policy gradients are noisy.** Without constraints like PPO clipping, training collapses into deterministic policies.
- **Attention is O(n²).** KV caching makes inference practical by avoiding recomputation.
- **MoE separates capacity from compute.** 100B total parameters with only 10B active per token.

---

## Sub-Module Overview

### Module 1.5.1: Deep Learning Fundamentals
**Duration:** 60 minutes | **File:** `01_Deep_Learning_Fundamentals.md`

| Topic | Why It Matters |
|-------|----------------|
| Neural network layers | Foundation for understanding model sizes (10B params = ?) |
| Backpropagation | How gradients are computed and why they matter |
| Optimizers (SGD → Adam → AdamW) | DiLoCo uses AdamW inner, Nesterov outer |
| Nesterov momentum | Critical for understanding pseudo-gradients |
| Learning rate schedules | Why warmup exists, why cosine decay works |

**Key Equations:**
```
Gradient descent:  θ = θ - lr × ∇loss(θ)
Adam update:       θ = θ - lr × m/(√v + ε)
Nesterov:          v = β×v + ∇loss(θ - lr×β×v)
```

---

### Module 1.5.2: Distributed Computing & GPUs
**Duration:** 60 minutes | **File:** `02_Distributed_Computing_and_GPUs.md`

| Topic                                | Why It Matters                                   |
| ------------------------------------ | ------------------------------------------------ |
| Bandwidth vs. latency                | Why 1000x bandwidth gap breaks internet training |
| GPU architecture (HBM, tensor cores) | Understanding compute vs. memory bound           |
| Data parallelism                     | Standard approach that DiLoCo improves           |
| All-reduce algorithm                 | The bottleneck DiLoCo eliminates                 |
| Ring all-reduce                      | Why 512 GPUs = 1,022 sequential steps            |
| FSDP                                 | Memory optimization through sharding             |

**Key Numbers:**
| Connection | Bandwidth | Latency |
|------------|-----------|---------|
| InfiniBand NDR | 400 Gb/s | <1 μs |
| Consumer internet | 1 Gb/s | 50 ms |
| Gap | 400× | 50,000× |

---

### Module 1.5.3: Reinforcement Learning Essentials
**Duration:** 60 minutes | **File:** `03_Reinforcement_Learning_Essentials.md`

| Topic | Why It Matters |
|-------|----------------|
| Policy, reward, advantage | GRPO vocabulary |
| Policy gradient theorem | Mathematical foundation for RL fine-tuning |
| On-policy vs. off-policy | Why async RL is hard (importance sampling) |
| PPO clipping | Prevents training collapse |
| GRPO | Prime Intellect's chosen algorithm (no critic) |
| Entropy collapse | Warning sign in RL training |

**Key Equations:**
```
Policy gradient:   ∇J = E[∇log π(a|s) × Q(s,a)]
PPO objective:     L = min(ρ×A, clip(ρ, 1-ε, 1+ε)×A)
GRPO advantage:    A = reward - mean(group_rewards)
```

---

### Module 1.5.4: LLM Architecture & Inference
**Duration:** 60 minutes | **File:** `04_LLM_Architecture_and_Inference.md`

| Topic | Why It Matters |
|-------|----------------|
| Transformer decoder layers | INTELLECT model structure |
| Self-attention (Q, K, V) | Core computation in every layer |
| Multi-head / Grouped-Query attention | GQA reduces KV cache 4× |
| Context length | INTELLECT-1: 8K, INTELLECT-3: 65K |
| KV cache | Why inference memory scales with sequence |
| Mixture of Experts (MoE) | INTELLECT-3: 106B total, 12B active |
| Continuous batching | vLLM optimization for throughput |

**Key Numbers:**
| Model | Layers | Hidden | Heads | Context |
|-------|--------|--------|-------|---------|
| INTELLECT-1 (10B) | 42 | 4,096 | 32/8 | 8,192 |
| INTELLECT-3 (106B MoE) | - | - | - | 65,536 |

---

## Dependency Map

```
                    Module 1.5.0 (You are here)
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
   Module 1.5.1        Module 1.5.2        Module 1.5.3
   (Deep Learning)     (Distributed)       (RL)
        │                   │                   │
        └─────────┬─────────┴─────────┬─────────┘
                  ▼                   ▼
             Module 1.5.4         Module 1
           (LLM Architecture)  (Bottleneck)
                  │                   │
                  └─────────┬─────────┘
                            ▼
                        Module 2
                        (DiLoCo)
```

**Reading Order:**
1. **Module 1.5.1** (Deep Learning) - Start here, no prerequisites
2. **Module 1.5.2** (Distributed) - Requires 1.5.1 for gradient concepts
3. **Module 1.5.3** (RL) - Requires 1.5.1 for optimization concepts
4. **Module 1.5.4** (LLM) - Requires 1.5.1 for neural network concepts
5. **Module 1** (Bottleneck) - Now ready for the main course

Modules 1.5.2, 1.5.3, and 1.5.4 can be read in any order after 1.5.1.

---

## What You'll Know After This Module

After completing Module 1.5, you will be able to:

| Skill | Validation |
|-------|------------|
| Explain what gradients are and how they're computed | Trace backprop through a 2-layer network |
| Compare SGD, Adam, AdamW, and Nesterov | Know which Prime Intellect uses where |
| Calculate all-reduce communication volume | 10B params × bf16 × 2 = 40 GB per sync |
| Explain why ring all-reduce is latency-sensitive | 512 GPUs = 1,022 sequential steps |
| Define advantage in policy gradients | A = Q(s,a) - V(s) = how much better than average |
| Explain PPO clipping | Prevents ratio ρ from exceeding [1-ε, 1+ε] |
| Describe GQA and why it saves memory | 4:1 ratio = 4× smaller KV cache |
| Explain KV cache and why it matters | Enables O(n) per-token generation vs. O(n²) |

---

## How to Use This Module

1. **Read sequentially within each sub-module.** Concepts build on each other.
2. **Don't memorize formulas—understand them.** Know why Adam has m/(√v + ε), not just that it does.
3. **Reference the Hard Numbers tables.** Experts know the exact values.
4. **Trace through the diagrams.** Ring all-reduce, attention, backprop—actually follow the arrows.
5. **Move to Module 1 when ready.** You'll know you're ready when the Core Concepts above feel familiar.

---

*Module Version: 1.0 | Last Updated: February 2026*
