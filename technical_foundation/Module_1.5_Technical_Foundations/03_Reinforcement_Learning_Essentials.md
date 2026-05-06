# Module 1.5.3: Reinforcement Learning Essentials

**Duration:** 60 minutes | **Prerequisites:** Module 1.5.1

---

## Core Concepts

> This module establishes the reinforcement learning foundations you need before understanding GRPO, prime-rl, and the INTELLECT-2/3 training methodology. Master these concepts—they are the load-bearing pillars for Module 7 and beyond.

**What you'll learn:**
- The RL vocabulary: policy, reward, trajectory, and how they map to language models
- Value functions and advantage estimation—the math behind "was this action good?"
- The policy gradient theorem and why it enables learning from rewards
- On-policy vs. off-policy training and why this distinction matters for distributed RL
- PPO and GRPO: the specific algorithms powering INTELLECT-2/3
- Entropy collapse and KL divergence constraints—the failure modes and guardrails

---

## Section 1: The Core RL Vocabulary

### Policy: The Decision-Making Function

A **policy** maps states to actions. Formally:

```
π(a|s) = P(action = a | state = s)
```

The policy is a probability distribution over possible actions, conditioned on the current state.

**In language models:**
- **State (s)** = the prompt plus all tokens generated so far
- **Action (a)** = the next token to generate
- **Policy π** = the language model itself

When you sample from an LLM, you're sampling from its policy. The model's weights encode π—adjusting weights adjusts which tokens become more or less likely.

**Analogy:** The policy is your decision-making strategy. Given a situation (state), it tells you the probability of each possible move (action). A chess player's policy might say: "In this position, 60% chance I should move the knight, 30% the bishop, 10% castle."

### Reward: The Feedback Signal

A **reward** r is a scalar number received after taking an action. It quantifies "how good was that action?"

```
r(s, a) → scalar value
```

**In language models, rewards can come from:**
- **Human preference:** Rater says response A is better than B
- **Math correctness:** Answer matches ground truth → reward = 1, otherwise 0
- **Code execution:** Code passes test cases → reward proportional to pass rate
- **Rule-based verification:** Response follows specified format

The reward is the only learning signal in RL. Unlike supervised learning where you have correct labels, RL must discover good behavior through reward feedback.

### Episode and Trajectory

An **episode** (or **trajectory**) is a complete sequence of interactions:

```
τ = (s₀, a₀, r₀, s₁, a₁, r₁, ..., sₜ, aₜ, rₜ)
```

**In language models:**
- Episode = generating a complete response to a prompt
- The trajectory includes every token generated
- Terminal state = end-of-sequence token or max length
- Reward typically assigned at episode end (sparse reward)

**Analogy:** A trajectory is one complete game. In chess, it's all moves from opening to checkmate. In LLMs, it's the full response from first token to final token.

---

## Section 2: Value Functions — Predicting Future Rewards

### Value Function V(s): How Good Is This State?

The **value function** estimates expected cumulative future reward from a state:

```
V(s) = E[R | start in state s, follow policy π]

Where R = r₀ + γr₁ + γ²r₂ + ... (discounted sum of rewards)
```

- **γ (gamma)** = discount factor, typically 0.99. Future rewards worth slightly less.
- V(s) answers: "On average, how much total reward will I get from here?"

**In language models:** V(s) estimates the expected final reward given the current partial response. High V means "the response is going well"; low V means "this is heading toward a bad outcome."

### Action-Value Q(s, a): How Good Is This Action?

The **Q-function** estimates expected return after taking a specific action:

```
Q(s, a) = E[R | take action a in state s, then follow policy π]
```

Q(s, a) tells you: "If I take this specific action here, then play normally afterward, what's my expected total reward?"

### Advantage A(s, a): Better or Worse Than Average?

The **advantage function** is the key quantity for policy gradients:

```
A(s, a) = Q(s, a) - V(s)
```

**Interpretation:**
- **A > 0**: This action is *better* than what the policy would typically do
- **A = 0**: This action is *exactly average* for this state
- **A < 0**: This action is *worse* than average

The advantage answers: "How much better (or worse) is this specific action compared to my usual behavior?"

**Why advantage matters:** We want to increase probability of above-average actions and decrease probability of below-average actions. The advantage tells us which is which.

### Temporal Difference (TD) Estimate

In practice, we estimate advantage using the **TD error**:

```
A(s, a) ≈ r + γV(s') - V(s)

Where:
- r     = reward received after action
- V(s') = value of next state
- V(s)  = value of current state
```

**Intuition:** The advantage is approximately "what I actually got" minus "what I expected to get." If I got more than expected, the action was good (positive advantage).

**Analogy:** You're at a restaurant expecting a 7/10 meal. You order the special (action). If it's a 9/10, the advantage is +2—you did better than expected. If it's a 5/10, the advantage is -2—you did worse.

---

## Section 3: Policy Gradient Theorem — Learning From Rewards

### The Goal: Maximize Expected Reward

RL's objective is to find policy parameters θ that maximize expected total reward:

```
J(θ) = E_π[R] = E[sum of rewards when following policy π_θ]
```

We want to adjust θ (the model weights) to increase J.

### The Policy Gradient

The **policy gradient theorem** tells us how to compute ∇J(θ):

```
∇J(θ) = E[∇log π_θ(a|s) × Q(s,a)]
```

**Breaking this down:**
- **∇log π_θ(a|s)**: Direction to increase probability of action a in state s
- **Q(s,a)**: How good that action was
- **Product**: Scale the probability-increasing direction by action quality

**Intuition:**
1. Compute ∇log π(a|s)—this points toward making action a more likely
2. Multiply by Q(s,a)—scale by how good the action was
3. Average across samples

**Result:** Good actions become more likely. Bad actions become less likely. Actions are weighted by exactly how good or bad they were.

### REINFORCE: The Simplest Policy Gradient Algorithm

```
REINFORCE Algorithm:
1. Sample trajectory τ = (s₀, a₀, r₀, ..., sₜ, aₜ, rₜ)
2. Compute total return R = Σᵢ rᵢ
3. For each timestep t:
   gradient = ∇log π_θ(aₜ|sₜ) × R
4. Update: θ = θ + learning_rate × average(gradients)
```

REINFORCE is the foundation. All modern policy gradient methods are refinements that reduce variance while preserving this core structure.

**The variance problem:** Using R instead of A(s,a) introduces high variance. If R is always positive (say, 0.5 to 1.0), even bad actions get positive gradients. Using advantage (A = Q - V) centers the signal around zero.

---

## Section 4: On-Policy vs. Off-Policy Training

### On-Policy: Learn From Your Own Actions

**On-policy** methods learn only from actions the current policy would take:

```
Generate data with policy π_θ → Train on that data → Policy becomes π_θ' →
Regenerate data with π_θ' → Train → ...
```

**Properties:**
- Data must be regenerated after each policy update
- Very stable—always learning from your own behavior
- Data-inefficient—throw away data after each update

### Off-Policy: Learn From Old Actions

**Off-policy** methods can learn from actions taken by a different policy:

```
Generate data with old policy π_old → Store in buffer →
Train current policy π_θ on stored data → Repeat
```

**Properties:**
- Can reuse historical data (data-efficient)
- Risk: distribution mismatch between data and current policy
- Requires correction mechanisms

### Why This Matters for Distributed RL

In Prime Intellect's architecture:
- **Inference workers** generate rollouts (responses)
- **Trainer** updates policy weights
- **Network latency** means inference workers have slightly old policy weights

This creates an inherently **off-policy** scenario. Rollouts generated by π_old are used to train π_new. Module 7 explains how prime-rl handles this with up to 4-8 step policy delays.

### Importance Sampling: Bridging the Gap

**Importance sampling** corrects for the distribution mismatch:

```
ρ = π_new(a|s) / π_old(a|s)
```

This ratio tells us:
- **ρ > 1**: New policy thinks action is MORE likely than old policy did
- **ρ = 1**: Both policies assign same probability
- **ρ < 1**: New policy thinks action is LESS likely than old policy did

**Correction:** Weight old samples by ρ. Actions the new policy agrees with get upweighted; actions it disagrees with get downweighted.

```
Corrected gradient = ρ × ∇log π_new(a|s) × A(s,a)
```

---

## Section 5: The Problem with Unbounded Policy Updates

### When Policy Gradients Explode

Consider a rare action that got high reward:

```
Example:
- π(a|s) = 0.001 (rare action, probability 0.1%)
- ∇log π(a|s) = 1/0.001 = 1000 (gradient of log scales inversely with probability)
- Q(s,a) = 10 (high reward)
- Gradient = 1000 × 10 = 10,000 (enormous update!)
```

**The problem:** Rare actions that succeed produce massive gradients. A single lucky sample can drastically change the policy.

### Training Collapse

Unbounded updates lead to **training collapse**:

1. **Policy becomes deterministic**: Always picks the action that got lucky once
2. **Exploration dies**: Other actions never get sampled
3. **Feedback loop**: No new data to correct the mistake
4. **Unrecoverable**: Model is stuck

**Symptoms:**
- Loss suddenly spikes or drops to zero
- Entropy crashes (see Section 8)
- Model outputs become repetitive or degenerate

**Analogy:** Imagine you're learning to cook and once made an amazing dish by accident with unusual ingredients. If you only ever make that dish afterward, you never learn proper technique and can't adapt to new ingredients.

---

## Section 6: PPO (Proximal Policy Optimization)

### The Key Insight: Limit Policy Change

**PPO** prevents catastrophic updates by limiting how much the policy can change in one update.

### The Probability Ratio

Define:
```
ρ = π_new(a|s) / π_old(a|s)
```

- **ρ = 1**: No change in policy
- **ρ = 1.5**: New policy makes action 50% more likely
- **ρ = 0.5**: New policy makes action 50% less likely

### The Clipped Objective

```
L_CLIP = min(ρ × A, clip(ρ, 1-ε, 1+ε) × A)

Where:
- ρ = probability ratio (π_new / π_old)
- A = advantage estimate
- ε = clip range (typically 0.1 to 0.2)
```

**How clipping works:**

**For positive advantage (good action, want to increase probability):**
- If ρ < 1 + ε: Normal gradient (encourage the action)
- If ρ > 1 + ε: Gradient capped (don't make it TOO much more likely)

**For negative advantage (bad action, want to decrease probability):**
- If ρ > 1 - ε: Normal gradient (discourage the action)
- If ρ < 1 - ε: Gradient capped (don't make it TOO much less likely)

### Numerical Example

```
ε = 0.2 (standard value)

Case 1: ρ = 1.1, A = +2
  Unclipped: 1.1 × 2 = 2.2
  Clipped:   min(2.2, 1.2 × 2) = min(2.2, 2.4) = 2.2
  → Normal update (ratio within bounds)

Case 2: ρ = 1.5, A = +2
  Unclipped: 1.5 × 2 = 3.0
  Clipped:   min(3.0, 1.2 × 2) = min(3.0, 2.4) = 2.4
  → Capped update (ratio exceeded 1.2)

Case 3: ρ = 2.0, A = +2
  Unclipped: 2.0 × 2 = 4.0
  Clipped:   min(4.0, 1.2 × 2) = min(4.0, 2.4) = 2.4
  → Heavily capped (policy trying to change too fast)
```

**The result:** Policy changes smoothly, typically no more than 20% per action per update (with ε = 0.2). Catastrophic shifts prevented.

---

## Section 7: GRPO (Group Relative Policy Optimization)

### The Problem GRPO Solves

Standard PPO requires a **value function** (critic) to estimate V(s) for computing advantages:

```
A(s, a) = Q(s, a) - V(s)
```

Training a separate value network:
- Doubles model complexity
- Adds training instability
- Requires balancing two objectives

### GRPO's Insight: Use Groups to Estimate Baseline

**GRPO** eliminates the learned value function by estimating the baseline from groups of responses:

```
GRPO Process:
1. For each prompt p, generate G responses: {y₁, y₂, ..., y_G}
2. Get rewards: {r₁, r₂, ..., r_G}
3. Baseline b = mean(r₁, r₂, ..., r_G)
4. Advantages: Aᵢ = rᵢ - b
5. Train: increase probability of responses with Aᵢ > 0
```

**Example with G = 4:**
```
Prompt: "Solve: 2x + 3 = 7"

Response 1: "x = 2" (correct)    → r₁ = 1
Response 2: "x = 5" (wrong)      → r₂ = 0
Response 3: "x = 2" (correct)    → r₃ = 1
Response 4: "x = 3" (wrong)      → r₄ = 0

Baseline b = (1 + 0 + 1 + 0) / 4 = 0.5

Advantages:
A₁ = 1 - 0.5 = +0.5 (above average → encourage)
A₂ = 0 - 0.5 = -0.5 (below average → discourage)
A₃ = 1 - 0.5 = +0.5 (above average → encourage)
A₄ = 0 - 0.5 = -0.5 (below average → discourage)
```

### Why GRPO Works for Reasoning Tasks

1. **Clear rewards:** Math/code have binary correctness signals
2. **No critic bias:** Baseline computed from actual samples, not learned estimate
3. **Simpler training:** One model, one objective
4. **Natural variance:** Multiple samples give robust baseline estimate

### Two-Sided Clipping: Prime Intellect's Innovation

Original GRPO only clipped updates in one direction. INTELLECT-2 discovered this causes instability with asynchronous training:

```
Standard (one-sided) clipping:
- Clips when ρ > 1 + ε for positive advantages
- NO clip when ρ >> 1 for negative advantages
- Problem: ρ = 5.0, A = -3 → loss = -15 (huge negative, explodes gradients)

Two-sided clipping (Prime Intellect):
For negative advantages: min(ρ, δ) × A

Where δ = 0.5 (INTELLECT-2 setting)

Now: ρ = 5.0, A = -3 → loss = min(5.0, 0.5) × -3 = -1.5 (bounded)
```

This prevents "huge loss values and gradient updates" that caused instability in early experiments.

---

## Section 8: Entropy and Policy Collapse

### What Is Entropy?

**Entropy** measures randomness (uncertainty) in a probability distribution:

```
H(π) = -Σ π(a|s) × log π(a|s)
```

**Properties:**
- **Maximum entropy:** Uniform distribution (all actions equally likely)
- **Zero entropy:** Deterministic policy (one action has probability 1)
- **Higher entropy:** More exploration, more diverse outputs

### Entropy Collapse: The Silent Killer

**Entropy collapse** occurs when the policy becomes too deterministic:

```
Healthy training:
- Token distribution: [0.2, 0.15, 0.12, 0.1, ...] (spread out)
- Entropy: ~3.5 bits

Collapsed policy:
- Token distribution: [0.99, 0.005, 0.003, 0.002, ...]
- Entropy: ~0.08 bits (near zero!)
```

**Symptoms:**
- Model outputs become repetitive
- Same response to different prompts
- Loses ability to explore alternatives
- Training stops improving

### Entropy Regularization

To prevent collapse, add entropy as a bonus to the reward:

```
Total objective = reward + α × H(π)

Where α = entropy coefficient (typically 0.001 to 0.01)
```

This encourages the policy to maintain some randomness, preserving exploration capability.

### Monitoring Entropy

| Entropy Trend | Interpretation | Action |
|---------------|----------------|--------|
| Stable | Healthy training | Continue |
| Slowly decreasing | Normal specialization | Monitor |
| Rapidly decreasing | Collapse warning | Reduce LR or increase α |
| Near zero | Policy collapsed | Stop, investigate, restart |

---

## Section 9: KL Divergence as Policy Constraint

### What Is KL Divergence?

**KL divergence** measures how different two probability distributions are:

```
KL(π_new || π_ref) = Σ π_new(a) × log(π_new(a) / π_ref(a))
```

**Properties:**
- KL ≥ 0 always
- KL = 0 only when distributions are identical
- Not symmetric: KL(P||Q) ≠ KL(Q||P)
- Higher KL = more different

### KL Penalty in RLHF

In reinforcement learning from human feedback, a KL penalty prevents the RL policy from drifting too far from the supervised fine-tuned (SFT) reference:

```
Reward_total = Reward_task - β × KL(π_RL || π_SFT)

Where β = KL penalty coefficient (0.01 to 0.1 typically)
```

**Why constrain with KL?**

1. **Prevent reward hacking:** Without constraint, policy finds degenerate ways to maximize reward that don't represent genuine improvement
2. **Preserve language quality:** SFT model was trained to produce coherent language; unconstrained RL can destroy this
3. **Stability:** Limits how fast policy can change globally (complement to PPO's per-action clipping)

### Example

```
SFT model output distribution: [0.3, 0.25, 0.2, ...]
RL model after 1000 steps:     [0.35, 0.22, 0.18, ...]  → KL ≈ 0.02 (small drift, OK)
RL model after 10000 steps:    [0.8, 0.05, 0.03, ...]   → KL ≈ 1.5 (large drift, penalized)
```

---

## Section 10: Hard Numbers Reference Table

| Concept | Typical Value | Context |
|---------|---------------|---------|
| **PPO clip ε** | 0.1-0.2 | Limits policy change per update |
| **GRPO group size G** | 16 | Responses per prompt for baseline estimation |
| **Two-sided clip δ** | 0.5 | INTELLECT-2 setting for negative advantages |
| **KL penalty coefficient β** | 0.01-0.1 | Balance task reward vs. drift from reference |
| **Learning rate (RL fine-tuning)** | 1e-6 to 1e-5 | Lower than pretraining (1e-4 to 1e-3) |
| **Entropy collapse threshold** | < 0.1 bits | Warning sign, investigate immediately |
| **Healthy entropy range** | 2-4 bits | Depends on vocabulary and temperature |
| **Discount factor γ** | 0.99-1.0 | Often 1.0 for episodic LLM tasks |
| **Importance ratio ρ = 1** | No policy change | Baseline comparison point |
| **Advantage = 0** | Exactly average | Action quality equals expected value |
| **Gradient clip (RL)** | 0.05-0.1 | Aggressive clipping for stability |

### INTELLECT-2/3 Specific Settings

| Parameter | INTELLECT-2 | INTELLECT-3 |
|-----------|-------------|-------------|
| **Base model** | QwQ-32B (32B params) | GLM-4.5-Air (106B total, 12B active) |
| **Algorithm** | GRPO with two-sided clip | IcePop (masked GRPO) |
| **Group size G** | 16 | 16 |
| **ε (positive clip)** | 0.2 | 0.2 |
| **δ (negative clip)** | 0.5 | Similar |
| **Gradient clip** | 0.05-0.1 | 0.1 |
| **max_async_level** | 4 steps | 8 steps |
| **Learning rate** | ~1e-6 | 1e-6 |

---

## Section 11: How This Connects to Prime Intellect

Everything in this module directly enables understanding Module 7 (Async RL and prime-rl):

### 1. GRPO Powers INTELLECT-2/3 Training

The GRPO algorithm covered in Section 7 is the core training method. Understanding group-based advantage estimation explains why prime-rl generates 16 rollouts per prompt.

### 2. Off-Policy Training Enables Asynchrony

Section 4's on-policy vs. off-policy distinction is critical. Prime-rl's architecture inherently creates policy lag between inference workers and the trainer. The 4-8 step max_async_level is possible because:
- Importance sampling corrects for distribution mismatch
- Two-sided clipping bounds gradient magnitudes
- Empirical validation shows quality doesn't degrade

### 3. Two-Sided Clipping Is Prime Intellect's Key Stability Innovation

Standard PPO clipping failed under asynchronous conditions. The δ parameter bounding negative-advantage updates (Section 7) directly solves the gradient explosion problem that plagued early INTELLECT-2 experiments.

### 4. Entropy Monitoring Prevents Silent Failures

During distributed training, entropy collapse can occur without immediate loss signals. The monitoring practices from Section 8 are implemented in prime-rl's training loops.

### 5. No Critic = Simpler Distributed Architecture

By eliminating the value function, GRPO removes a synchronization point. There's no separate critic model to distribute, update, or coordinate. This architectural simplicity enables prime-rl's clean separation of Orchestrator, Trainer, and Inference.

---

## Summary

You now understand the reinforcement learning fundamentals underlying Prime Intellect's training methodology:

**Core vocabulary:**
- **Policy π(a|s)** = the language model's token distribution
- **Reward r** = scalar feedback (math correctness, code execution, etc.)
- **Advantage A(s,a)** = how much better/worse than average

**Key algorithms:**
- **REINFORCE**: Foundational policy gradient, high variance
- **PPO**: Clips probability ratios to prevent catastrophic updates
- **GRPO**: Estimates baseline from groups, eliminates critic network

**Critical concepts for distributed RL:**
- **Off-policy training**: Learning from slightly stale policy's outputs
- **Importance sampling**: Correcting for distribution mismatch
- **Two-sided clipping**: Prime Intellect's stability innovation for async training

**Failure modes and guardrails:**
- **Entropy collapse**: Monitor entropy, add regularization
- **KL divergence**: Constrain drift from reference policy
- **Gradient explosion**: Aggressive clipping (0.05-0.1)

This foundation prepares you for:
- **Module 7**: Understanding prime-rl's asynchronous architecture, Shardcast weight distribution, and the full INTELLECT-2/3 training pipeline
- **Module 8**: Appreciating why INTELLECT models achieve strong benchmark results through RL fine-tuning

The mathematics and intuitions you've built here—advantage estimation, policy gradients, clipping mechanisms—are the exact algorithms executing on Prime Intellect's distributed GPU clusters during every training step.
