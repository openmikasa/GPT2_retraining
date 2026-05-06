# Guiding Tutorial: Assessment

## What You'll Learn

This guide covers how to evaluate your trained models. You will understand:

- How to run the assessment script on trained checkpoints
- What each metric measures and why it matters
- How to compare checkpoints across training to track progress
- How to interpret results (what's good, what's concerning)
- How to detect emergent behaviors through metrics

## Prerequisites

Complete these guides before continuing:
- [01_SETUP.md](01_SETUP.md) - Environment Setup
- [02_UNDERSTANDING_MODEL.md](02_UNDERSTANDING_MODEL.md) - Model Architecture
- [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md) - Data Pipeline
- [04_PRETRAINING.md](04_PRETRAINING.md) - Pretraining
- [05_SFT.md](05_SFT.md) - Supervised Fine-Tuning
- [06_GRPO_RL.md](06_GRPO_RL.md) - GRPO Training
- [07_REWARDS.md](07_REWARDS.md) - Reward Design

## Estimated Time

~30 minutes

---

## 1. Running Assessment

### Basic Usage

```bash
python scripts/assess.py --checkpoint checkpoints/rl/best.npz
```

This evaluates the best RL checkpoint on the validation set.

### Full Options

```bash
python scripts/assess.py \
    --checkpoint checkpoints/rl/best.npz \
    --data data/rl/val.jsonl \
    --samples 100 \
    --temperature 0.7 \
    --verbose \
    --output results/assessment.json
```

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--checkpoint` | `checkpoints/rl/best.npz` | Path to model checkpoint |
| `--data` | `data/rl/val.jsonl` | Path to evaluation data |
| `--samples` | `100` | Number of samples to evaluate |
| `--temperature` | `0.7` | Sampling temperature |
| `--verbose` | `False` | Print example outputs |
| `--output` | `None` | Save results to JSON file |

### Comparing Multiple Checkpoints

To track progress across training:

```bash
python scripts/assess.py --compare-dir checkpoints/rl/
```

This evaluates all checkpoints in the directory and shows a comparison table.

---

## 2. Understanding the Assessment Process

**File**: `scripts/assess.py`

The assessment script performs these steps:

### 2.1 Load Model and Data

```python
model = load_model(checkpoint_path)
tokenizer = get_tokenizer()
dataset = RLDataset(args.data, tokenizer=tokenizer, shuffle=False)
```

### 2.2 Generate Responses

For each problem in the validation set:

```python
for problem in problems:
    prompt_ids = mx.array([problem["prompt_ids"]])

    # Generate response
    generated = model.generate(
        prompt_ids,
        max_new_tokens=max_length,
        temperature=temperature,
        top_k=50,
        stop_tokens=[tokenizer.eos_token_id],
    )

    # Decode response text
    response_ids = generated[:, prompt_len:]
    response = tokenizer.decode(response_ids[0].tolist())
```

### 2.3 Compute Metrics

For each response:

```python
# Accuracy: is the answer correct?
acc = accuracy_reward(response, problem["answer"])

# Format: does it have proper tags?
fmt = format_reward(response)

# Emergent patterns: self-verification behaviors
patterns = count_verification_patterns(response)
```

### 2.4 Aggregate Results

```python
results["accuracy"] = results["correct"] / results["total"]
results["format_rate"] = results["format_valid"] / results["total"]
results["avg_length"] = np.mean(results["lengths"])
results["avg_verification"] = np.mean(results["verification_counts"])
results["avg_reflection"] = np.mean(results["reflection_counts"])
```

---

## 3. Metrics Explained

### 3.1 Accuracy

```
accuracy = (number of correct answers) / (total questions)
```

**What it measures**: The fraction of problems where the model's extracted answer matches the ground truth.

**Interpretation:**
- 0% - Model cannot solve any problems (expected before RL)
- 5-15% - Some learning occurring (typical for 124M model after RL)
- 20%+ - Strong performance for this model size
- Note: GPT-2 124M base model scores ~0% on GSM8K without training

**Why binary**: Uses the same binary accuracy reward from training (see [07_REWARDS.md](07_REWARDS.md)).

### 3.2 Format Rate

```
format_rate = (number with perfect format) / (total questions)
```

**What it measures**: The fraction of responses with valid `<think>...</think>` and `<answer>...</answer>` structure.

**Interpretation:**
- Should stay high (>90%) throughout RL training
- If it drops significantly, format_weight may be too low
- Perfect format = proper tags, non-empty content, correct order, single occurrence

### 3.3 Average Response Length

```
avg_length = mean(character count of all responses)
```

**What it measures**: How much the model "thinks" before answering.

**Interpretation:**
- **Increasing length** during training often indicates emergence of more detailed reasoning
- **Stable length** is neutral
- **Exploding length** may indicate reward hacking (investigate)

**Why it matters**: DeepSeek-R1 observed that response length naturally increases as models learn to "think longer" on harder problems. This is a key emergence indicator.

### 3.4 Verification Count

```
avg_verification = mean(count of verification patterns per response)
```

**What it measures**: How often the model uses phrases like "Let me check", "Verify", "Confirm".

**Interpretation:**
- 0.0 early in training is normal
- Sudden increase = "aha moment" (emergent self-verification)
- Higher values correlate with better accuracy

### 3.5 Reflection Count

```
avg_reflection = mean(count of reflection patterns per response)
```

**What it measures**: How often the model uses phrases like "Wait", "Actually", "Hmm", "Let me rethink".

**Interpretation:**
- Indicates the model is reconsidering its approach
- Often accompanies self-correction behaviors
- Emergence of reflection is a positive sign

---

## 4. Comparing Checkpoints Over Training

### Using --compare-dir

```bash
python scripts/assess.py --compare-dir checkpoints/rl/ --samples 50
```

**Output example:**

```
============================================================
Checkpoint Comparison
============================================================
Checkpoint         Accuracy     Format     Length     Verify
------------------------------------------------------------
step_100               5.0%      98.0%        245       0.12
step_200               8.0%      97.0%        268       0.25
step_500              12.0%      96.0%        312       0.58
step_1000             15.0%      95.0%        356       0.87
best                  18.0%      94.0%        398       1.23
```

### What to Look For

**Healthy training progression:**
1. **Accuracy increases** steadily or in steps
2. **Format stays high** (>90%)
3. **Length may increase** (emergence indicator)
4. **Verification increases** (emergent self-checking)

**Warning signs:**
1. **Accuracy drops** - KL too low, training unstable
2. **Format crashes** - Format weight too low
3. **Length explodes** - Possible reward hacking
4. **Accuracy plateaus early** - KL too high, try lower value

---

## 5. Interpreting Results

### What's Good

| Observation | Interpretation |
|-------------|----------------|
| Accuracy improving | Model is learning |
| Format stable >90% | Structure preserved |
| Length increasing moderately | More detailed reasoning |
| Verification appearing | Emergent self-checking |
| Sudden accuracy jump | Phase transition (positive) |

### What's Concerning

| Observation | Interpretation | Action |
|-------------|----------------|--------|
| Format degrading | Format weight too low | Increase `format_weight` |
| Accuracy drops | Training unstable | Increase KL coefficient |
| Accuracy plateaus early | Not enough exploration | Decrease KL or increase temp |
| Length exploding | Reward hacking | Investigate responses |
| No emergence by step 1000 | May need more training | Continue training |

### Example Verbose Output

With `--verbose`, you see actual model responses:

```
--- Example 1 ---
Q: A store sells notebooks for $3 each. If Sarah buys 5 notebooks...
Expected: 15
Response: <think>
Let me solve this step by step.
Sarah buys 5 notebooks at $3 each.
Total cost = 5 * 3 = 15
Let me verify: 5 times 3 is indeed 15.
</think>
<answer>15</answer>
Correct: True, Format: 1.00
```

This lets you qualitatively assess:
- Is the reasoning coherent?
- Are there emergent behaviors?
- Where is the model making mistakes?

---

## 6. Emergent Behavior Detection

### What to Track

The assessment script tracks three categories of emergent behaviors:

| Category | Patterns | Significance |
|----------|----------|--------------|
| **Verification** | "Let me check", "Verify" | Active answer checking |
| **Reflection** | "Wait", "Actually", "Hmm" | Reconsidering approach |
| **Self-correction** | "No, that's wrong", "Mistake" | Catching errors |

### Typical Emergence Timeline

Based on DeepSeek-R1 observations:

```
Step 0-500:    Little to no verification patterns
Step 500-1000: Occasional verification appears
Step 1000+:    "Aha moment" - sudden increase in self-checking
```

### Detecting Phase Transitions

A phase transition is a sudden qualitative change in behavior. Signs include:

1. **Verification count jumps** from <0.2 to >1.0 per response
2. **Accuracy jumps** several percentage points in few steps
3. **Response length increases** noticeably

These transitions are not gradual - they're often sudden "discoveries" that spread through the policy.

### Programmatic Tracking

Save results to JSON for analysis:

```bash
python scripts/assess.py --checkpoint checkpoints/rl/step_500.npz --output results/step_500.json
python scripts/assess.py --checkpoint checkpoints/rl/step_1000.npz --output results/step_1000.json
```

Then analyze the JSON files to plot metrics over time.

---

## 7. Checkpoint Questions

Before continuing, verify your understanding:

1. **Running Assessment**: What command would you use to assess a checkpoint with 200 samples and save results to a JSON file?

2. **Accuracy Metric**: If the assessment shows 10% accuracy on 100 samples, how many problems did the model answer correctly?

3. **Format Health**: Your model shows accuracy increasing from 5% to 15%, but format_rate dropped from 98% to 75%. Is this good or bad? What should you do?

4. **Emergence Detection**: You notice avg_verification jumped from 0.1 to 0.8 between step 800 and step 1000. What does this indicate?

5. **Length Changes**: Your model's average response length went from 200 characters at step 100 to 600 characters at step 2000. Should you be concerned?

6. **Checkpoint Comparison**: What metric would you prioritize when choosing which checkpoint to use for deployment?

<details>
<summary>Answers</summary>

1. `python scripts/assess.py --checkpoint <path> --samples 200 --output results.json`

2. **10 problems** (10% of 100 = 10)

3. **This is concerning.** Accuracy improvement at the cost of format degradation suggests format_weight is too low. Increase `format_weight` and retrain.

4. **Emergence of self-verification.** This is the "aha moment" - the model discovered that checking its work improves accuracy. This is a positive sign.

5. **Maybe, maybe not.** Moderate increase is expected (model "thinks longer"). But 3x increase warrants investigation. Check responses manually - if reasoning is coherent and detailed, it's fine. If it's repetitive or rambling, there may be reward hacking.

6. **Accuracy** (on held-out validation set), assuming format_rate is acceptable (>90%). The best checkpoint should have highest validation accuracy with good format compliance.

</details>

---

## 8. Next Steps

Continue to [09_ABLATIONS.md](09_ABLATIONS.md) to learn how to run systematic experiments to understand the impact of different hyperparameters.

---

*This guide covers model assessment using `scripts/assess.py`. For understanding the reward functions that drive these metrics, see [07_REWARDS.md](07_REWARDS.md). For the theoretical background on emergent behaviors, see [TUTORIAL.md Chapter 8](../TUTORIAL.md#chapter-8-emergent-behaviors).*
