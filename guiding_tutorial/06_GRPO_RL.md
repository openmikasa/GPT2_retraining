# 06: GRPO Reinforcement Learning

## What You'll Learn

In this guide, you will:
- Understand the GRPO (Group Relative Policy Optimization) algorithm
- Master the GRPOConfig parameters and their practical implications
- Walk through the GRPO trainer implementation in `src/training/grpo.py`
- Run RL training and interpret key metrics
- Recognize training patterns and potential issues
- Prepare for analyzing rewards and emergent behaviors

## Prerequisites

Complete the following guides before starting:
- [01_SETUP.md](01_SETUP.md) - Environment setup
- [02_MODEL.md](02_MODEL.md) - Understanding the model architecture
- [03_DATA.md](03_DATA.md) - Data preparation
- [04_PRETRAIN.md](04_PRETRAIN.md) - Pretraining fundamentals
- [05_SFT.md](05_SFT.md) - Supervised Fine-Tuning (you should have a trained SFT model)

## Estimated Time

- **Understanding**: ~1 hour
- **Training**: 8-12 hours (M4 Max)
- **Total**: 9-13 hours

---

## 1. GRPO Algorithm Recap

GRPO is the reinforcement learning algorithm used by DeepSeek-R1 to achieve emergent reasoning capabilities. For a comprehensive theoretical treatment, see **TUTORIAL.md Chapter 5**.

### Core Idea

Instead of training a neural reward model (which can be hacked), GRPO uses:
1. **Rule-based rewards**: Binary accuracy + format compliance
2. **Group-relative advantages**: Compare responses to the same question
3. **KL penalty**: Prevent the policy from drifting too far from SFT

### Algorithm Summary

For each training step:
1. Sample a batch of questions
2. Generate G responses per question (exploration)
3. Compute rewards for each response
4. Calculate group-relative advantages: `(r - mean) / (std + eps)`
5. Update policy using clipped policy gradient + KL penalty

---

## 2. GRPOConfig Parameters

### The Configuration Dataclass

```python
@dataclass
class GRPOConfig:
    """GRPO RL configuration with ablation support."""
    # Model paths
    model_path: str = "checkpoints/sft/best.npz"
    ref_model_path: str = "checkpoints/sft/best.npz"

    # GRPO core parameters
    learning_rate: float = 3e-6
    kl_coefficient: float = 0.001
    clip_epsilon: float = 0.2

    # Sampling
    samples_per_question: int = 8  # G in GRPO
    temperature: float = 1.0
    max_response_length: int = 512
    top_k: int = 50

    # Batch settings
    batch_size: int = 16
    gradient_accumulation_steps: int = 2

    # Training
    total_steps: int = 2000
    assess_interval: int = 100
    log_interval: int = 10

    # Reward configuration (for ablations)
    accuracy_weight: float = 1.0
    format_weight: float = 0.1
    length_bonus: bool = False
    length_target: int = 200

    # Checkpointing
    checkpoint_dir: str = "checkpoints/rl"
    save_interval: int = 500
```

### Parameter Deep-Dive

#### Core RL Parameters

| Parameter | Default | Practical Guidance |
|-----------|---------|-------------------|
| `learning_rate` | 3e-6 | Very small - RL updates should be gentle. Increase to 1e-5 if training too slow, decrease to 1e-6 if unstable |
| `kl_coefficient` | 0.001 | Low value allows exploration. Increase to 0.01 if policy diverges too much from SFT |
| `clip_epsilon` | 0.2 | Standard PPO value. Prevents overly large policy updates |

#### Sampling Parameters

| Parameter | Default | Practical Guidance |
|-----------|---------|-------------------|
| `samples_per_question` (G) | 8 | More samples = better advantage estimates but slower. DeepSeek used 16 |
| `temperature` | 1.0 | Higher = more exploration. Try 0.8 for more consistent but less diverse outputs |
| `max_response_length` | 512 | Increase if model truncates reasoning. Watch memory usage |
| `top_k` | 50 | Limits sampling to top 50 tokens. Lower = more focused |

#### Reward Weights

| Parameter | Default | Practical Guidance |
|-----------|---------|-------------------|
| `accuracy_weight` | 1.0 | Keep at 1.0 - this is the primary objective |
| `format_weight` | 0.1 | Lower than accuracy. Increase to 0.2-0.3 if format degrades |
| `length_bonus` | False | Enable for experiments on reasoning length |

---

## 3. Code Walkthrough: src/training/grpo.py

### 3.1 GRPO Class Structure

The GRPO trainer is organized as a class with clear method responsibilities:

```python
class GRPO:
    """
    Group Relative Policy Optimization trainer.

    Implements the GRPO algorithm from DeepSeek-R1:
    1. Sample G responses per question
    2. Compute rewards for each response
    3. Calculate group-relative advantages
    4. Update policy with clipped objective
    """

    def __init__(self, model, ref_model, tokenizer, config):
        self.model = model          # Policy being trained
        self.ref_model = ref_model  # Frozen reference (SFT)
        self.tokenizer = tokenizer
        self.config = config
        self.optimizer = optim.AdamW(learning_rate=config.learning_rate)
```

### 3.2 Response Generation

The `generate_responses()` method samples G responses per prompt:

```python
def generate_responses(
    self,
    prompts: List[Dict],
    G: int,
) -> Tuple[List[str], List[mx.array], List[mx.array]]:
    """
    Generate G responses per prompt.
    """
    all_responses = []
    all_prompt_ids = []
    all_response_ids = []

    for prompt_data in prompts:
        prompt_ids = mx.array([prompt_data["prompt_ids"]])

        for _ in range(G):
            # Generate response
            generated = self.model.generate(
                prompt_ids,
                max_new_tokens=self.config.max_response_length,
                temperature=self.config.temperature,
                top_k=self.config.top_k,
                stop_tokens=[self.tokenizer.eos_token_id],
            )

            # Extract response tokens (after prompt)
            prompt_len = prompt_ids.shape[1]
            response_ids = generated[:, prompt_len:]

            # Decode response
            response_text = self.tokenizer.decode(response_ids[0].tolist())

            all_responses.append(response_text)
            all_prompt_ids.append(prompt_ids)
            all_response_ids.append(response_ids)

    return all_responses, all_prompt_ids, all_response_ids
```

**Key Point**: Each question gets G different responses due to temperature sampling. This diversity is essential for computing meaningful advantages.

### 3.3 Reward Computation

The `compute_rewards()` method combines accuracy and format rewards:

```python
def compute_rewards(
    self,
    responses: List[str],
    ground_truths: List[str],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Compute rewards for a batch of responses.
    """
    accuracy_rewards = np.array([
        accuracy_reward(r, gt) for r, gt in zip(responses, ground_truths)
    ])

    format_rewards = np.array([format_reward(r) for r in responses])

    # Length bonus (optional, for ablations)
    if self.config.length_bonus:
        length_rewards = np.array([
            1.0 if len(r) > self.config.length_target else len(r) / self.config.length_target
            for r in responses
        ])
    else:
        length_rewards = np.zeros(len(responses))

    # Total reward
    total = (
        self.config.accuracy_weight * accuracy_rewards +
        self.config.format_weight * format_rewards +
        0.05 * length_rewards
    )

    return total, {
        "accuracy": accuracy_rewards,
        "format": format_rewards,
        "length": length_rewards,
    }
```

**Design Decisions**:
- Accuracy is binary (0 or 1) - no partial credit
- Format reward is proportional to tag presence (0.25 per tag)
- Accuracy dominates (weight 1.0 vs 0.1)

### 3.4 Group-Relative Advantage Computation

This is the **key insight** of GRPO - the `compute_advantages()` method:

```python
def compute_advantages(self, rewards: np.ndarray, G: int) -> np.ndarray:
    """
    Compute group-relative advantages.

    For each question, normalize rewards across the G samples.
    """
    # Reshape to (num_questions, G)
    num_questions = len(rewards) // G
    rewards = rewards.reshape(num_questions, G)

    # Compute advantages: (r - mean) / (std + eps)
    mean = rewards.mean(axis=1, keepdims=True)
    std = rewards.std(axis=1, keepdims=True)
    advantages = (rewards - mean) / (std + 1e-8)

    return advantages.flatten()
```

**Why This Works**:
1. **Questions have different difficulties**: An easy question might have all correct answers (rewards = [1,1,1,1,1,1,1,1]). A hard question might have all wrong (rewards = [0,0,0,0,0,0,0,0]).
2. **Normalization within groups**: After normalization, both groups have mean 0 and std 1
3. **Relative comparison**: "Better than average for this question" gets positive advantage
4. **No absolute scale needed**: Works without knowing question difficulty in advance

**Example**:
```
Question 1 (easy): rewards = [1, 1, 1, 1, 0, 1, 1, 1]
  mean = 0.875, std = 0.331
  advantages = [0.38, 0.38, 0.38, 0.38, -2.64, 0.38, 0.38, 0.38]
  The wrong answer gets strongly negative advantage

Question 2 (hard): rewards = [0, 0, 0, 1, 0, 0, 0, 0]
  mean = 0.125, std = 0.331
  advantages = [-0.38, -0.38, -0.38, 2.64, -0.38, -0.38, -0.38, -0.38]
  The one correct answer gets strongly positive advantage
```

### 3.5 Log Probability Computation

The `compute_log_probs()` method calculates how likely each response is under a policy:

```python
def compute_log_probs(
    self,
    model: GPT,
    input_ids: mx.array,
    response_ids: mx.array,
) -> mx.array:
    """
    Compute log probabilities of response tokens.
    """
    # Concatenate prompt and response
    full_ids = mx.concatenate([input_ids, response_ids], axis=1)

    # Get logits
    logits, _ = model(full_ids)

    # Get log probs for response tokens only
    prompt_len = input_ids.shape[1]
    response_logits = logits[:, prompt_len-1:-1, :]

    # Compute log softmax
    log_probs = mx.log(mx.softmax(response_logits, axis=-1) + 1e-10)

    # Gather log probs for actual tokens
    token_log_probs = mx.take_along_axis(
        log_probs,
        response_ids[:, :, None],
        axis=-1
    ).squeeze(-1)

    # Sum log probs for sequence
    sequence_log_probs = mx.sum(token_log_probs, axis=1)

    return sequence_log_probs
```

This is used for:
- Computing the policy ratio (current vs reference)
- KL divergence penalty

### 3.6 GRPO Loss Function

The `grpo_loss()` method implements the clipped policy gradient with KL penalty:

```python
def grpo_loss(
    self,
    prompt_ids: mx.array,
    response_ids: mx.array,
    advantages: mx.array,
) -> Tuple[mx.array, Dict[str, float]]:
    """
    Compute GRPO loss.
    """
    # Compute log probs under current and reference policy
    log_probs = self.compute_log_probs(self.model, prompt_ids, response_ids)
    with mx.stop_gradient():
        ref_log_probs = self.compute_log_probs(self.ref_model, prompt_ids, response_ids)

    # Ratio for clipping
    ratio = mx.exp(log_probs - ref_log_probs)

    # Clipped objective
    advantages_mx = mx.array(advantages)
    clipped_ratio = mx.clip(ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon)

    policy_loss = -mx.minimum(
        ratio * advantages_mx,
        clipped_ratio * advantages_mx
    )

    # KL penalty
    kl_div = ref_log_probs - log_probs

    # Total loss
    loss = mx.mean(policy_loss) + self.config.kl_coefficient * mx.mean(kl_div)

    return loss, metrics
```

**Components**:
1. **Ratio**: `exp(log_pi - log_pi_ref)` = `pi / pi_ref` - how much the policy changed
2. **Clipping**: Prevents ratio from going outside [0.8, 1.2] (with epsilon=0.2)
3. **Policy gradient**: Multiply ratio by advantage - increase probability of good responses
4. **KL penalty**: Penalize divergence from reference model

### 3.7 Full Training Step

The `train_step()` method orchestrates everything:

```python
def train_step(self, batch: List[Dict]) -> Dict[str, float]:
    """
    Execute one GRPO training step.
    """
    G = self.config.samples_per_question

    # 1. Generate G responses per question
    responses, prompt_ids, response_ids = self.generate_responses(batch, G)

    # 2. Get ground truth answers (repeated G times)
    ground_truths = []
    for problem in batch:
        ground_truths.extend([problem["answer"]] * G)

    # 3. Compute rewards
    rewards, reward_components = self.compute_rewards(responses, ground_truths)

    # 4. Compute group-relative advantages
    advantages = self.compute_advantages(rewards, G)

    # 5. GRPO update (mini-batch processing)
    for i in range(0, len(prompt_ids), self.config.batch_size):
        # Compute loss and gradients
        loss, grads = nn.value_and_grad(self.model, loss_fn)(self.model)
        self.optimizer.update(self.model, grads)

    # 6. Track emergent behaviors
    verification_counts = [count_verification_patterns(r) for r in responses]
    metrics["verification_count"] = np.mean([c["verification"] for c in verification_counts])

    return metrics
```

---

## 4. Running RL Training

### Step 1: Prepare Data

If you haven't already:

```bash
python scripts/01_prepare_data.py --task rl
```

This creates:
- `data/rl/train.jsonl` - Training problems (more challenging than SFT)
- `data/rl/val.jsonl` - Validation problems

### Step 2: Verify SFT Checkpoint

Ensure your SFT model exists:

```bash
ls checkpoints/sft/best.npz
```

### Step 3: Run Training

```bash
python scripts/04_train_rl.py
```

Or with a custom config:

```bash
python scripts/04_train_rl.py --config configs/gpt2_124m.yaml
```

### Step 4: Monitor Progress

You'll see output like:

```
Loading data...
Loading model from checkpoints/sft/best.npz...
Model parameters: 124,439,808

Starting GRPO training (ablation: default)...
Config: accuracy_weight=1.0, format_weight=0.1, kl_coefficient=0.001

step 10: loss=0.0234, reward=0.15+/-0.32, acc=5.0%, fmt=95.0%, len=245, time=12.3s
step 20: loss=0.0198, reward=0.18+/-0.35, acc=7.5%, fmt=96.2%, len=258, time=11.8s
...
step 100: loss=0.0145, reward=0.25+/-0.38, acc=12.5%, fmt=97.5%, len=312, time=10.5s
  [assess] accuracy=10.0%, format=98.0%, length=298

step 200: loss=0.0112, reward=0.32+/-0.40, acc=18.0%, fmt=98.0%, len=345, time=10.2s
  Saved best model (acc=15.0%)
```

---

## 5. Metrics to Watch

### Primary Metrics

| Metric | What It Means | Target |
|--------|---------------|--------|
| `accuracy_rate` | % of responses with correct answers | Increasing over time |
| `format_rate` | % of responses with proper tags | Stay high (~95%+) |
| `reward_mean` | Average total reward | Increasing |
| `reward_std` | Variance in rewards | Some variance is healthy |

### Secondary Metrics

| Metric | What It Means | Significance |
|--------|---------------|--------------|
| `response_length` | Average token count | May increase (more reasoning) |
| `verification_count` | Self-verification patterns | Emergence indicator |
| `reflection_count` | Reflection patterns ("let me think...") | Emergence indicator |
| `loss` | Policy gradient loss | Should decrease/stabilize |

### Emergence Indicators

Watch for these signals of emergent reasoning:
1. **Response length increase**: Model learns to "think longer"
2. **Verification appearance**: "Let me check my work..."
3. **Accuracy jumps**: Sudden improvements (phase transitions)

---

## 6. Expected Training Behavior

### Accuracy Progression

Typical accuracy trajectory:

| Steps | Accuracy | What's Happening |
|-------|----------|------------------|
| 0-100 | 5% | Initial exploration, mostly wrong |
| 100-500 | 5% -> 10% | Learning basic patterns |
| 500-1000 | 10% -> 15% | Consolidating successful strategies |
| 1000-2000 | 15% -> 20%+ | Fine-tuning, possible emergence |

### Format Stability

- Should stay above 90% throughout
- Small dips are normal during exploration
- If drops below 80%, increase `format_weight`

### Response Length

- May increase by 50-100% during training
- Indicates model learning to reason more
- Watch for "runaway" length (possible reward hacking)

---

## 7. Troubleshooting

### Training Instability

**Symptoms**: Loss spikes, accuracy oscillates wildly, NaN values

**Solutions**:
1. Increase `kl_coefficient` (try 0.01 or 0.1)
2. Decrease `learning_rate` (try 1e-6)
3. Reduce `temperature` (try 0.8)
4. Decrease `clip_epsilon` (try 0.1)

### Reward Hacking

**Symptoms**: Reward increases but accuracy doesn't, response length explodes

**Solutions**:
1. Check reward function implementation
2. Add/increase length penalty
3. Increase `kl_coefficient` to stay closer to SFT
4. Review generated samples manually

### Format Degradation

**Symptoms**: `format_rate` drops significantly during training

**Solutions**:
1. Increase `format_weight` (try 0.2 or 0.3)
2. Check that SFT model was properly trained
3. Reduce `kl_coefficient` more gradually

### No Improvement

**Symptoms**: Accuracy stays flat, rewards don't increase

**Solutions**:
1. Increase `samples_per_question` (try 16)
2. Increase `temperature` (try 1.2) for more exploration
3. Check that reward functions are working correctly
4. Verify data difficulty is appropriate

### Slow Training

**Symptoms**: Steps take too long, can't complete training

**Solutions**:
1. Reduce `samples_per_question` (try 4)
2. Reduce `max_response_length` (try 256)
3. Reduce `batch_size`
4. Use smaller assessment sample size

---

## 8. Ablation Studies

The codebase supports ablation experiments:

```bash
# Run all ablations
python scripts/04_train_rl.py --ablations

# Run specific ablation
python scripts/04_train_rl.py --ablation accuracy_only
python scripts/04_train_rl.py --ablation high_format
python scripts/04_train_rl.py --ablation low_kl
python scripts/04_train_rl.py --ablation high_kl
```

### Available Ablations

| Name | Changes | Expected Outcome |
|------|---------|------------------|
| `accuracy_only` | format_weight=0 | Format may degrade |
| `high_format` | format_weight=0.5 | More stable format, slower accuracy gains |
| `low_kl` | kl=0.0001 | More exploration, risk of instability |
| `high_kl` | kl=0.01 | More stable, limited improvement |
| `more_samples` | G=16 | Better advantages, slower training |
| `high_temp` | temp=1.2 | More exploration |
| `low_temp` | temp=0.7 | Less exploration, more consistent |

---

## 9. Checkpoint Questions

Before moving to reward analysis, verify your understanding:

1. **Why do we sample multiple responses per question?**
   <details>
   <summary>Answer</summary>
   To compute group-relative advantages. Comparing responses to the same question gives a relative measure of quality without needing absolute reward calibration.
   </details>

2. **What does a KL coefficient of 0.001 mean practically?**
   <details>
   <summary>Answer</summary>
   Very weak regularization - the policy is allowed to diverge significantly from the SFT model. This enables more exploration but risks instability. DeepSeek found this works with reliable (rule-based) rewards.
   </details>

3. **Why is the clip_epsilon set to 0.2?**
   <details>
   <summary>Answer</summary>
   It limits how much the policy ratio can change in a single update. With epsilon=0.2, the ratio is clipped to [0.8, 1.2], preventing overly aggressive updates that could destabilize training.
   </details>

4. **What happens if all G responses to a question are correct?**
   <details>
   <summary>Answer</summary>
   The rewards are all 1.0, so the mean is 1.0 and std is 0. All advantages become 0 (normalized to mean). This question provides no learning signal - all responses are equally good.
   </details>

5. **Why might response length increase during RL training?**
   <details>
   <summary>Answer</summary>
   Longer reasoning often leads to correct answers (more steps = more thorough). Since accuracy reward is binary (no length penalty), extra tokens are "free" if they help reach the right answer.
   </details>

---

## 10. Next Steps

Your RL-trained model should now show:
- Improved accuracy over SFT baseline
- Maintained format compliance
- Possibly emergent reasoning patterns

Continue to **[07_REWARDS.md](07_REWARDS.md)** to:
- Deep-dive into reward function design
- Understand accuracy and format rewards
- Learn about reward debugging and tuning
- Explore advanced reward configurations

---

## Theory Deep-Dive

For comprehensive theoretical coverage of GRPO and related algorithms, see:
- **TUTORIAL.md Chapter 5**: "GRPO (Group Relative Policy Optimization)"
  - Section 5.1: Motivation
  - Section 5.2: The Algorithm (mathematical formulation)
  - Section 5.3: Why GRPO Works
  - Section 5.4: The KL Trade-off
  - Section 5.5: Mathematical Connection to PPO

Also relevant:
- **Chapter 4**: "The RLHF Paradigm" - context on why RL for LLMs
- **Chapter 6**: "CISPO and Beyond" - next-generation algorithms
- **Chapter 8**: "Emergent Behaviors" - what to look for
