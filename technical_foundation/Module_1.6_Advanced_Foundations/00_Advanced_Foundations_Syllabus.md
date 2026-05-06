# Module 1.6: Advanced AI Engineering Foundations Syllabus

**Purpose:** Build on Module 1.5 with cutting-edge techniques for context utilization, knowledge transfer, and autonomous agents

**Total Duration:** ~3 hours | **Prerequisites:** Module 1.5 (all sub-modules)

---

## Why This Module Exists

> **Problem:** Module 1.5 covered fundamentals. Modern AI engineering requires understanding how these fundamentals fail at scale and what techniques overcome those failures.

When you read "128K context window," you need to know:
- What effective context length actually means
- Why models fail at aggregation despite perfect passkey retrieval
- The 2-4x gap between claimed and usable context

When you encounter distillation in distributed training, you need to know:
- How to transfer knowledge without Chain-of-Thought traces
- What privileged information is and how to leverage it
- Why self-distillation eliminates the teacher-student dichotomy

When building code agents, you need to know:
- What world models provide beyond pattern matching
- How "vibe coding" differs from "agentic engineering"
- Why GRPO variants like CISPO fix PPO's token exclusion problem

**This module fills those gaps.**

---

## Core Concepts

> These are the load-bearing ideas you MUST internalize:

- **Effective context << Claimed context.** Most models achieve 25-50% of advertised capability on complex tasks.
- **NIAH tests are necessary but insufficient.** 100% passkey retrieval ≠ usable long-context capability.
- **Privileged information distillation bypasses CoT.** You can distill from frontier models using only action trajectories.
- **World models simulate execution, not patterns.** CWM predicts program state transitions, enabling correctness reasoning.
- **Agentic engineering is autonomous software development.** The shift from human-guided prompting to AI-planned implementation.
- **CISPO > PPO for agents.** Clipping importance sampling weights preserves all tokens' gradients.

---

## Sub-Module Overview

### Module 1.6.1: Context Length Reality
**Duration:** 45 minutes | **File:** `01_Context_Length_Reality.md`

| Topic | Why It Matters |
|-------|----------------|
| Claimed vs. effective context | Why "128K context" often means "32K usable" |
| RULER benchmark | 4 task categories exposing real capabilities |
| Failure modes | Distractor confusion, aggregation collapse, verbatim copying |
| Model-size impact | Yi-34B >> Yi-6B despite same 200K training |
| 2024-2026 progress | Which models actually hit 128K+ effective |

**Key Numbers:**
| Model | Claimed | Effective | Gap |
|-------|---------|-----------|-----|
| GPT-4 (2024) | 128K | 64K | 50% |
| Yi-34B | 200K | 32K | 84% |
| Jamba-1.5-large | 256K | >128K | <50% |

**Builds on:** Module 1.5.4 (LLM Architecture & Inference)

---

### Module 1.6.2: Knowledge Distillation & Self-Improvement
**Duration:** 60 minutes | **File:** `02_Knowledge_Distillation.md`

| Topic | Why It Matters |
|-------|----------------|
| Standard distillation | Teacher → Student knowledge transfer |
| Privileged Information Distillation | Learning from hidden reasoning traces |
| π-Distill algorithm | Joint teacher-student training without CoT |
| OPSD | On-policy self-distillation for OOD generalization |
| Self-distillation paradigms | SDTT, MiniLLM, continual learning |

**Key Equations:**
```
π-Distill:  J(θ) = α × J_Teacher(θ) + (1-α) × J_Student(θ)
OPSD:       Reverse KL penalty between student and PI-conditioned teacher
MiniLLM:    Reverse KLD prevents overestimating low-probability regions
```

**Builds on:** Module 1.5.1 (Deep Learning Fundamentals), Module 1.5.3 (RL Essentials)

---

### Module 1.6.3: Code World Models & Agent Engineering (Capstone)
**Duration:** 75 minutes | **File:** `03_Code_World_Models_Agents.md`

| Topic | Why It Matters |
|-------|----------------|
| World models for code | Simulating execution vs. pattern matching |
| CWM training pipeline | 8T pre-train → 5T mid-train → 100B SFT → 172B RL |
| Vibe coding vs. agentic engineering | Human-guided vs. autonomous development |
| GLM-5 architecture | 744B total / 40B active MoE with DSA |
| CISPO algorithm | Fixing PPO's token exclusion problem |
| Agent post-training | MiniMax M2.1's data synthesis strategies |

**Key Numbers:**
| Model | Total Params | Active Params | Context | Key Benchmark |
|-------|--------------|---------------|---------|---------------|
| CWM | 32B | 32B (dense) | 131K | SWE-bench 65.8% |
| GLM-5 | 744B | 40B (MoE) | 200K | Intelligence Index 50 |
| MiniMax M2.1 | ~230B | ~10B (MoE) | - | SWE-bench 74.0% |

**Builds on:** Module 1.5.3 (RL Essentials), Module 1.5.4 (LLM Architecture)

---

## Dependency Map

```
Module 1.5 (Technical Foundations)
├── 1.5.1: Deep Learning Fundamentals
├── 1.5.2: Distributed Computing & GPUs
├── 1.5.3: RL Essentials
└── 1.5.4: LLM Architecture & Inference
         │
         ├──────────────────────────────┐
         ▼                              │
Module 1.6 (Advanced AI Engineering)    │
├── 1.6.1: Context Length Reality ◄─────┘
│         (requires 1.5.4)
├── 1.6.2: Knowledge Distillation
│         (requires 1.5.1, 1.5.3)
└── 1.6.3: Code World Models & Agents ← CAPSTONE
          (requires 1.5.3, 1.5.4, 1.6.1, 1.6.2)
         │
         ▼
Module 1: Centralized Training Bottleneck
         │
         ▼
Module 2: DiLoCo Core Innovation
```

**Reading Order:**
1. **Module 1.6.1** (Context Length) - Start here after 1.5.4
2. **Module 1.6.2** (Distillation) - Requires 1.5.1 and 1.5.3
3. **Module 1.6.3** (Code World Models & Agents) - Capstone integrating all prior concepts

---

## Broader AI Landscape

This module covers techniques from across the industry:

| Source | Organization | Key Contribution |
|--------|--------------|------------------|
| RULER benchmark | NVIDIA | Exposing context length reality |
| π-Distill / OPSD | ServiceNow + Mila | Privileged information distillation |
| CWM | Meta FAIR | Code world models with execution traces |
| GLM-5 | Zhipu AI (Tsinghua) | Vibe coding to agentic engineering |
| MiniMax M2.1 | MiniMax | CISPO algorithm and agent post-training |

**Prime Intellect Connections:**
- Module 1.6.2: Distillation techniques applicable to distributed training scenarios
- Module 1.6.3: Agent training insights connect to prime-rl verifiers and sandbox environments

---

## What You'll Know After This Module

After completing Module 1.6, you will be able to:

| Skill | Validation |
|-------|------------|
| Evaluate real context capabilities | Identify the 4 RULER task categories and what each tests |
| Explain why NIAH is insufficient | Name 3+ failure modes hidden by passkey retrieval |
| Compare distillation approaches | Distinguish π-Distill, OPSD, standard KD, and self-distillation |
| Define privileged information | Explain what's available at training but not inference |
| Explain world models for code | Describe how CWM differs from standard code LLMs |
| Distinguish vibe coding from agentic engineering | Define both paradigms and when each applies |
| Compare PPO vs. CISPO | Explain why clipping importance sampling preserves tokens |
| Apply agent training insights | Connect SWE-bench, sandbox verification, and RL training |

---

## How to Use This Module

1. **Complete Module 1.5 first.** This module assumes that foundation.
2. **Study the Hard Numbers tables.** These are the metrics experts know by heart.
3. **Trace the dependency chains.** World models require RL knowledge; distillation requires optimization knowledge.
4. **Connect to Prime Intellect.** Each sub-module notes where techniques map to the company's stack.
5. **Move to Module 1 when ready.** You're ready when the Core Concepts above feel intuitive.

---

## Source Materials

| Topic | Source | Citation |
|-------|--------|----------|
| Context Length | RULER paper | arXiv:2404.06654 |
| PID | ServiceNow paper | arXiv:2602.04942 |
| Code World Models | Meta CWM paper | arXiv:2510.02387 |
| GLM-5 | Zhipu AI paper | arXiv:2602.15763 |
| MiniMax M2.1 | MiniMax blog | minimax.io |
| Self-distillation | Multiple sources | See 02_Knowledge_Distillation.md |

---

*Module Version: 1.0 | Last Updated: February 2026*
