# Guiding Tutorial: Ablations

## What You'll Learn

This guide covers ablation studies - systematic experiments that isolate the effect of individual variables. You will understand:

- What ablations teach us about GRPO training
- The available ablation configurations and their expected effects
- How to run single ablations or the full ablation suite
- How to analyze and compare results across experiments
- How to design your own ablation experiments

## Prerequisites

Complete these guides before continuing:
- [01_SETUP.md](01_SETUP.md) - Environment Setup
- [02_UNDERSTANDING_MODEL.md](02_UNDERSTANDING_MODEL.md) - Model Architecture
- [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md) - Data Pipeline
- [04_PRETRAINING.md](04_PRETRAINING.md) - Pretraining
- [05_SFT.md](05_SFT.md) - Supervised Fine-Tuning
- [06_GRPO_RL.md](06_GRPO_RL.md) - GRPO Training
- [07_REWARDS.md](07_REWARDS.md) - Reward Design
- [08_ASSESSMENT.md](08_ASSESSMENT.md) - Model Assessment

## Estimated Time

Varies significantly:
- Reading this guide: ~30 minutes
- Running single ablation: 8-12 hours
- Running all ablations: 2-7 days (can run in parallel if hardware allows)
- Analysis: 1-2 hours

---

## 1. What Ablations Teach Us

### The Scientific Method for ML

Ablation studies answer the question: **"What happens if I change just one thing?"**

They help you understand:
- Which components are essential vs. optional
- The sensitivity of training to different hyperparameters
- Trade-offs between different design choices
- Why certain configurations work better than others

### Why Ablations Matter for GRPO

GRPO has several interacting components:
- Accuracy reward weight
- Format reward weight
- KL divergence coefficient
- Number of samples per question
- Sampling temperature

Without ablations, you cannot know which of these matters most for your task.

---

## 2. Available Ablation Configurations

**File**: `src/training/grpo.py` - `run_ablations()` function

### 2.1 Ablation Overview Table

| Ablation | Parameter Changed | Default | Ablation Value | Expected Effect |
|----------|-------------------|---------|----------------|-----------------|
| `accuracy_only` | `format_weight` | 0.1 | 0.0 | Format degrades, accuracy may be slightly higher |
| `high_format` | `format_weight` | 0.1 | 0.5 | Format preserved strongly, may slow accuracy gains |
| `low_kl` | `kl_coefficient` | 0.001 | 0.0001 | More exploration, higher potential but risk instability |
| `high_kl` | `kl_coefficient` | 0.001 | 0.01 | Safer training, but limited improvement ceiling |
| `more_samples` | `samples_per_question` | 8 | 16 | Better advantage estimates, but 2x slower |
| `high_temp` | `temperature` | 1.0 | 1.2 | More exploration, more diverse responses |
| `low_temp` | `temperature` | 1.0 | 0.7 | More exploitation, more consistent but less diverse |

### 2.2 Detailed Ablation Descriptions

#### accuracy_only

```python
{"accuracy_weight": 1.0, "format_weight": 0.0}
```

**What it tests**: Is format reward necessary?

**Expected behavior**:
- Model may stop using `<think>` tags if it finds shortcuts
- Pure accuracy optimization
- Risk of losing the reasoning structure

**What to watch**: Does format_rate crash? If so, format reward is essential.

#### high_format

```python
{"accuracy_weight": 1.0, "format_weight": 0.5}
```

**What it tests**: What happens with stronger format enforcement?

**Expected behavior**:
- Format will definitely be preserved
- But model may focus too much on format over correctness
- Accuracy improvement may be slower

**What to watch**: Is accuracy noticeably lower than baseline?

#### low_kl

```python
{"kl_coefficient": 0.0001}
```

**What it tests**: What happens with more aggressive exploration?

**Expected behavior**:
- Policy can diverge more from SFT baseline
- Potential for larger improvements
- But also risk of instability or mode collapse

**What to watch**: Does training become unstable? Do metrics oscillate wildly?

**DeepSeek's insight**: Low KL works when rewards are reliable (rule-based). If you see instability, try a higher value.

#### high_kl

```python
{"kl_coefficient": 0.01}
```

**What it tests**: What happens when we constrain exploration?

**Expected behavior**:
- Very stable training
- Policy stays close to SFT model
- But limited room for improvement

**What to watch**: Does accuracy plateau early?

#### more_samples

```python
{"samples_per_question": 16}
```

**What it tests**: Do more samples per question help?

**Expected behavior**:
- Better advantage estimates (more variance in the group)
- More stable gradient updates
- But 2x the generation cost per step

**What to watch**: Is the improvement worth the compute cost?

**Note**: DeepSeek uses G=16. Reducing to G=8 or G=4 is a compute-quality trade-off.

#### high_temp

```python
{"temperature": 1.2}
```

**What it tests**: What happens with more diverse sampling?

**Expected behavior**:
- More varied responses per question
- May discover novel strategies faster
- But also more noise in gradients

**What to watch**: Is diversity helping or hurting?

#### low_temp

```python
{"temperature": 0.7}
```

**What it tests**: What happens with more focused sampling?

**Expected behavior**:
- More consistent responses
- May converge faster to local optimum
- But may miss better global solutions

**What to watch**: Does it converge faster? Does it plateau at lower accuracy?

---

## 3. Running Ablations

### 3.1 Run All Ablations

```bash
python scripts/04_train_rl.py --ablations
```

This runs all 8 ablation configurations sequentially:
1. default
2. accuracy_only
3. high_format
4. low_kl
5. high_kl
6. more_samples
7. high_temp
8. low_temp

**Output**: Each ablation saves to its own checkpoint directory:
- `checkpoints/rl_default/`
- `checkpoints/rl_accuracy_only/`
- `checkpoints/rl_high_format/`
- etc.

### 3.2 Run Single Ablation

```bash
python scripts/04_train_rl.py --ablation accuracy_only
```

Available options:
- `accuracy_only`
- `high_format`
- `low_kl`
- `high_kl`
- `more_samples`
- `high_temp`
- `low_temp`

### 3.3 Custom Ablations

Override specific parameters for custom experiments:

```bash
python scripts/04_train_rl.py \
    --accuracy-weight 1.0 \
    --format-weight 0.2 \
    --kl-coef 0.005 \
    --temperature 0.9
```

### 3.4 Quick Mode for Testing

Test ablation setup before long runs:

```bash
python scripts/04_train_rl.py --ablation low_kl --quick
```

This runs 50 steps instead of 2000, useful for debugging.

---

## 4. Analyzing Results

### 4.1 Metrics Files

Each ablation saves metrics to:
```
checkpoints/rl_{ablation_name}/metrics.json
```

**Structure**:
```json
[
  {
    "step": 1,
    "loss": 0.234,
    "reward_mean": 0.156,
    "reward_std": 0.289,
    "accuracy_rate": 0.05,
    "format_rate": 0.98,
    "response_length": 256,
    "verification_count": 0.12,
    "reflection_count": 0.08,
    "time": 45.2
  },
  // ... more steps
]
```

### 4.2 Compare Final Results

After running ablations, compare with assessment:

```bash
# Assess each ablation's best checkpoint
python scripts/assess.py --checkpoint checkpoints/rl_default/best.npz --output results/default.json
python scripts/assess.py --checkpoint checkpoints/rl_accuracy_only/best.npz --output results/accuracy_only.json
python scripts/assess.py --checkpoint checkpoints/rl_low_kl/best.npz --output results/low_kl.json
# ... etc
```

### 4.3 Comparison Table

Create a comparison table from results:

| Ablation | Accuracy | Format Rate | Avg Length | Verification |
|----------|----------|-------------|------------|--------------|
| default | 15.0% | 95.0% | 356 | 0.87 |
| accuracy_only | 12.0% | 45.0% | 198 | 0.23 |
| high_format | 13.0% | 99.0% | 342 | 0.65 |
| low_kl | 18.0% | 92.0% | 412 | 1.12 |
| high_kl | 10.0% | 97.0% | 298 | 0.45 |
| more_samples | 17.0% | 94.0% | 378 | 0.95 |
| high_temp | 14.0% | 91.0% | 389 | 0.78 |
| low_temp | 13.0% | 96.0% | 312 | 0.56 |

### 4.4 Key Questions to Answer

1. **Is format reward necessary?**
   - Compare `accuracy_only` vs `default`
   - If format crashes without reward, it's essential

2. **How sensitive is training to KL?**
   - Compare `low_kl` vs `default` vs `high_kl`
   - Find the sweet spot for your task

3. **Are more samples worth the cost?**
   - Compare `more_samples` vs `default`
   - Calculate: (accuracy_gain) / (extra_time)

4. **What temperature works best?**
   - Compare `low_temp` vs `default` vs `high_temp`
   - Consider both final accuracy and emergence

---

## 5. Designing Your Own Experiments

### 5.1 Experiment Planning

Before running, define:

1. **Hypothesis**: What do you expect to happen?
2. **Variable**: What exactly are you changing?
3. **Baseline**: What are you comparing against?
4. **Metrics**: How will you measure success?
5. **Compute budget**: How long can you train?

### 5.2 Example Custom Experiments

#### Experiment: Optimal Format Weight

```bash
# Run sweep
python scripts/04_train_rl.py --format-weight 0.05
python scripts/04_train_rl.py --format-weight 0.1
python scripts/04_train_rl.py --format-weight 0.2
python scripts/04_train_rl.py --format-weight 0.3
python scripts/04_train_rl.py --format-weight 0.5
```

**Analysis**: Plot accuracy vs format_rate for each. Find the Pareto frontier.

#### Experiment: KL Coefficient Sweep

```bash
python scripts/04_train_rl.py --kl-coef 0.0001
python scripts/04_train_rl.py --kl-coef 0.0005
python scripts/04_train_rl.py --kl-coef 0.001
python scripts/04_train_rl.py --kl-coef 0.005
python scripts/04_train_rl.py --kl-coef 0.01
```

**Analysis**: Look for the "Goldilocks" value - enough exploration without instability.

#### Experiment: Sample Count vs Compute

```bash
python scripts/04_train_rl.py --samples 4
python scripts/04_train_rl.py --samples 8
python scripts/04_train_rl.py --samples 16
python scripts/04_train_rl.py --samples 32
```

**Analysis**: For each, compute: accuracy / training_time. Find the most efficient.

### 5.3 Combining Changes

Once you understand individual effects, try combinations:

```bash
# Best from your experiments
python scripts/04_train_rl.py \
    --format-weight 0.15 \
    --kl-coef 0.0005 \
    --samples 12 \
    --temperature 0.9
```

**Warning**: Interactions may be non-linear. A combination that looks good on paper may not work in practice. Always test.

---

## 6. Research Questions to Explore

These are open questions that ablations can help answer:

### 6.1 Reward Design

- **Q**: What's the minimum format_weight that prevents degeneration?
- **Q**: Does adding a length bonus help or hurt?
- **Q**: Can you reward verification patterns directly?

### 6.2 Optimization

- **Q**: How does learning rate interact with KL coefficient?
- **Q**: Is there a better LR schedule for RL?
- **Q**: Does gradient accumulation help stability?

### 6.3 Sampling

- **Q**: Is there a sample efficiency vs quality trade-off?
- **Q**: Does temperature schedule (starting high, ending low) help?
- **Q**: Can you use importance sampling to reduce samples needed?

### 6.4 Emergence

- **Q**: Do different hyperparameters affect when emergence happens?
- **Q**: Can you accelerate emergence with specific configurations?
- **Q**: Is emergence robust to hyperparameter changes?

---

## 7. Final Checkpoint Questions

Before completing this tutorial series, verify your understanding:

1. **Purpose**: Why do we run ablation studies instead of just using the default configuration?

2. **accuracy_only**: What do you expect to see in the `accuracy_only` ablation? Why is this informative?

3. **KL Trade-off**: Explain the trade-off between `low_kl` and `high_kl` configurations.

4. **Analysis**: You ran ablations and found that `low_kl` achieved 18% accuracy while `default` achieved 15%. Is `low_kl` definitively better? What else should you check?

5. **Custom Experiment**: Design an ablation experiment to test whether temperature scheduling (high temp early, low temp late) improves training. What would you compare?

6. **Compute Planning**: You want to run a full ablation suite but only have 24 hours. How would you prioritize which ablations to run?

<details>
<summary>Answers</summary>

1. Ablations isolate the effect of individual variables. Without them, you can't know which components matter, which hyperparameters are sensitive, or why your training succeeded/failed.

2. **Expected**: Format rate will likely degrade (drop below 90%), response length may decrease, verification patterns may not emerge as strongly. **Why informative**: Confirms that format reward is necessary to maintain the reasoning structure during RL.

3. **low_kl (0.0001)**: More exploration, policy can diverge significantly from SFT baseline. Higher potential gains but risk of instability. **high_kl (0.01)**: Policy stays close to SFT, very stable training but limited improvement potential. The trade-off is exploration vs stability.

4. **Not definitively.** You should also check:
   - Training stability (did low_kl oscillate?)
   - Format rate (is format degraded?)
   - Emergence metrics (verification counts)
   - Run multiple seeds to confirm it's not random variance

5. **Design**:
   - Baseline: constant temperature=1.0
   - Ablation 1: high_temp (1.2) for first half, low_temp (0.7) for second half
   - Ablation 2: low_temp (0.7) for first half, high_temp (1.2) for second half
   - Compare final accuracy, format rate, and emergence timing

6. **Priority order**:
   1. `accuracy_only` - Tests if format reward is essential
   2. `low_kl` vs `high_kl` - Tests sensitivity to main hyperparameter
   3. `more_samples` - Tests if default samples are sufficient

   Skip `high_temp`/`low_temp` initially as temperature effects are usually smaller than KL effects.

</details>

---

## 8. Congratulations!

You have completed the full GRPO RL training tutorial series. You now understand:

- How to set up and run the training pipeline
- The architecture of language models
- Data preparation for pre-training, SFT, and RL
- Pre-training dynamics and loss curves
- Supervised fine-tuning for instruction following
- GRPO reinforcement learning
- Reward design for math problems
- Model assessment and metric interpretation
- Ablation studies for systematic experimentation

### Next Steps

1. **Run the full pipeline** on your hardware
2. **Experiment** with different ablations
3. **Try other tasks** beyond math (code, logic)
4. **Scale up** to larger models when possible
5. **Read the papers** in `research/papers/` for deeper understanding

### Further Reading

- [TUTORIAL.md](../TUTORIAL.md) - Comprehensive theoretical reference
- [DeepSeek-R1 paper](../research/papers/deepseek_r1.pdf) - Original GRPO algorithm
- [MiniMax-M1 paper](../research/papers/minimax_m1.pdf) - CISPO improvements

---

*This guide completes the tutorial series. For ongoing reference, see the main [TUTORIAL.md](../TUTORIAL.md) document.*
