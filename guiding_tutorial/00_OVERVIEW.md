# Guiding Tutorial: Overview

## What You'll Learn

This tutorial series provides a comprehensive, hands-on guide to training language models using Reinforcement Learning (RL) techniques. By completing this tutorial, you will:

- Set up a complete MLX-based training environment on Apple Silicon
- Understand the architecture and components of small language models
- Prepare and process datasets for different training stages
- Execute pretraining from scratch to build foundational language capabilities
- Fine-tune models using Supervised Fine-Tuning (SFT) for instruction following
- Apply Group Relative Policy Optimization (GRPO) for RL-based alignment
- Design and implement reward functions for steering model behavior
- Assess model quality through systematic evaluation
- Conduct ablation studies to understand the impact of different choices

## Prerequisites

Before starting this tutorial, you should have:

- **Hardware**: Mac with Apple Silicon (M1/M2/M3/M4 series) - M4 Max recommended for reasonable training times
- **Software**: macOS with Python 3.10 or later
- **Knowledge**: Basic understanding of Python programming and machine learning concepts
- **Time**: Approximately 20-30 hours for full completion (see breakdown below)

## Learning Path

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LLM RL Training Learning Path                        │
└─────────────────────────────────────────────────────────────────────────────┘

    ┌─────────┐     ┌──────────────────┐     ┌─────────────┐
    │  Setup  │────▶│ Model Understanding│────▶│  Data Prep  │
    │  (01)   │     │       (02)        │     │    (03)     │
    └─────────┘     └──────────────────┘     └─────────────┘
                                                    │
                    ┌───────────────────────────────┘
                    │
                    ▼
    ┌─────────────────┐     ┌─────────┐     ┌───────────┐
    │   Pretraining   │────▶│   SFT   │────▶│  GRPO RL  │
    │      (04)       │     │  (05)   │     │   (06)    │
    └─────────────────┘     └─────────┘     └───────────┘
                                                  │
                    ┌─────────────────────────────┘
                    │
                    ▼
    ┌───────────┐     ┌──────────────┐     ┌────────────┐
    │  Rewards  │────▶│  Assessment  │────▶│  Ablations │
    │   (07)    │     │     (08)     │     │    (09)    │
    └───────────┘     └──────────────┘     └────────────┘
```

## Time Estimate Breakdown

All training times estimated for **M4 Max** (128GB unified memory). Times will vary based on your hardware configuration.

| Step | Topic | Activity Time | Training Time | Total |
|------|-------|---------------|---------------|-------|
| 01 | Setup | 15-30 min | - | **15-30 min** |
| 02 | Understanding the Model | ~1 hr reading | - | **~1 hr** |
| 03 | Data Preparation | ~30 min | - | **~30 min** |
| 04 | Pretraining | 30 min understanding | 4-6 hrs | **4.5-6.5 hrs** |
| 05 | Supervised Fine-Tuning (SFT) | 30 min understanding | 2-3 hrs | **2.5-3.5 hrs** |
| 06 | GRPO Reinforcement Learning | 1 hr understanding | 8-12 hrs | **9-13 hrs** |
| 07 | Rewards | ~30 min reading | - | **~30 min** |
| 08 | Assessment | ~30 min | - | **~30 min** |
| 09 | Ablations | varies | hours to days | **varies** |

**Minimum Total Time**: ~18-25 hours (excluding ablations)

> **Tip**: Training steps (04, 05, 06) can run overnight or in the background while you work on other tasks.

## How to Use These Docs

### This Tutorial vs. TUTORIAL.md

This guiding tutorial series and `TUTORIAL.md` serve complementary purposes:

| This Tutorial (00-09) | TUTORIAL.md |
|----------------------|-------------|
| **Hands-on, step-by-step** | **Theoretical deep-dive** |
| Focuses on *doing* | Focuses on *understanding* |
| Procedural instructions | Conceptual explanations |
| Code examples and commands | Architecture and theory |
| Quick reference | Comprehensive reference |

**Recommended Approach**:
1. Follow this guiding tutorial for practical steps
2. Reference `TUTORIAL.md` when you want deeper understanding of *why* something works
3. Use the checkpoint questions in each guide to verify your understanding

### Navigation

Each document in this series follows a consistent structure:
- **What you'll learn** - Learning objectives
- **Prerequisites** - What you need before starting
- **Estimated time** - How long to budget
- **Step-by-step instructions** - The actual work
- **Checkpoint** - Questions to verify understanding
- **Next steps** - Link to the next document

## Quick Reference: Training Phases

| Phase | Script | Purpose | Output |
|-------|--------|---------|--------|
| **Pretraining** | `train.py` | Build foundational language model | Base model weights |
| **SFT** | `sft.py` | Teach instruction following | Instruction-tuned model |
| **GRPO RL** | `grpo.py` | Align with human preferences | RL-aligned model |

### Key Configuration Files

| File | Purpose |
|------|---------|
| `config.yaml` | Pretraining hyperparameters |
| `sft_config.yaml` | SFT hyperparameters |
| `grpo_config.yaml` | GRPO RL hyperparameters |
| `reward_config.yaml` | Reward function settings |

## Getting Started

Ready to begin? Start with:

**[01_SETUP.md](01_SETUP.md)** - Environment Setup

---

*This tutorial series is designed for practitioners who want to understand LLM training end-to-end, from pretraining through RL alignment, using Apple Silicon hardware.*
