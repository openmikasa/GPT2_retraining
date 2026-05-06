# LLM Training: A Researcher's Guide
## From Pre-training to Reinforcement Learning

---

## Table of Contents

### Part I: Foundations
- [Chapter 1: The Transformer Architecture](#chapter-1-the-transformer-architecture)
  - [1.1 Historical Context: Why Transformers?](#11-historical-context-why-transformers)
  - [1.2 The Attention Mechanism](#12-the-attention-mechanism)
  - [1.3 Causal Masking for Language Models](#13-causal-masking-for-language-models)
  - [1.4 Position Information](#14-position-information)
  - [1.5 The Feed-Forward Network](#15-the-feed-forward-network)
  - [1.6 Layer Normalization](#16-layer-normalization)
  - [1.7 Modern Architectural Variations](#17-modern-architectural-variations)
- [Chapter 2: Language Model Training](#chapter-2-language-model-training)
  - [2.1 The Language Modeling Objective](#21-the-language-modeling-objective)
  - [2.2 Training Dynamics](#22-training-dynamics)
  - [2.3 Optimization: AdamW](#23-optimization-adamw)
  - [2.4 Learning Rate Scheduling](#24-learning-rate-scheduling)
  - [2.5 Gradient Clipping](#25-gradient-clipping)
  - [2.6 Data Considerations](#26-data-considerations)
- [Chapter 3: From Completion to Instruction Following](#chapter-3-from-completion-to-instruction-following)
  - [3.1 The Problem with Raw Pre-trained Models](#31-the-problem-with-raw-pre-trained-models)
  - [3.2 Supervised Fine-Tuning (SFT)](#32-supervised-fine-tuning-sft)
  - [3.3 DeepSeek's Cold-Start SFT](#33-deepseeks-cold-start-sft)
  - [3.4 The Alignment Tax](#34-the-alignment-tax)

### Part II: Reinforcement Learning for LLMs
- [Chapter 4: The RLHF Paradigm](#chapter-4-the-rlhf-paradigm)
  - [4.1 Why RL?](#41-why-rl)
  - [4.2 The Classic RLHF Pipeline](#42-the-classic-rlhf-pipeline)
  - [4.3 Problems with Neural Reward Models](#43-problems-with-neural-reward-models)
- [Chapter 5: GRPO (Group Relative Policy Optimization)](#chapter-5-grpo-group-relative-policy-optimization)
  - [5.1 Motivation](#51-motivation)
  - [5.2 The Algorithm](#52-the-algorithm)
  - [5.3 Why GRPO Works](#53-why-grpo-works)
  - [5.4 The KL Trade-off](#54-the-kl-trade-off)
  - [5.5 Mathematical Connection to PPO](#55-mathematical-connection-to-ppo)
- [Chapter 6: CISPO and Beyond](#chapter-6-cispo-and-beyond)
  - [6.1 The Problem with Clipping](#61-the-problem-with-clipping)
  - [6.2 CISPO: Clipped Importance Sampling Policy Optimization](#62-cispo-clipped-importance-sampling-policy-optimization)
  - [6.3 The Research Frontier](#63-the-research-frontier)
- [Chapter 7: Reward Design](#chapter-7-reward-design)
  - [7.1 The Reward Hypothesis](#71-the-reward-hypothesis)
  - [7.2 Accuracy Rewards](#72-accuracy-rewards)
  - [7.3 Format Rewards](#73-format-rewards)
  - [7.4 Reward Combination](#74-reward-combination)
  - [7.5 The Language Consistency Reward](#75-the-language-consistency-reward-optional)
- [Chapter 8: Emergent Behaviors](#chapter-8-emergent-behaviors)
  - [8.1 What is Emergence?](#81-what-is-emergence)
  - [8.2 Emergent Reasoning in DeepSeek-R1](#82-emergent-reasoning-in-deepseek-r1)
  - [8.3 Why Does Emergence Happen?](#83-why-does-emergence-happen)
  - [8.4 Monitoring for Emergence](#84-monitoring-for-emergence)

### Part III: Implementation
- [Chapter 9: Codebase Organization](#chapter-9-codebase-organization)
- [Chapter 10: Running the Pipeline](#chapter-10-running-the-pipeline)
- [Chapter 11: What Success Looks Like](#chapter-11-what-success-looks-like)

### Part IV: Research Context
- [Chapter 12: Evolution Timeline](#chapter-12-evolution-timeline)
- [Chapter 13: Open Research Questions](#chapter-13-open-research-questions)
- [Chapter 14: Key Papers](#chapter-14-key-papers)
- [Chapter 15: Summary](#chapter-15-summary)

### Appendices
- [Appendix A: Glossary](#appendix-a-glossary)
- [Appendix B: Hardware Notes](#appendix-b-hardware-notes)

---

# Part I: Foundations

## Chapter 1: The Transformer Architecture

### 1.1 Historical Context: Why Transformers?

Before 2017, sequence modeling was dominated by RNNs (Recurrent Neural Networks) and LSTMs (Long Short-Term Memory networks). These had fundamental limitations:

1. **Sequential computation**: Each token depends on the previous hidden state → cannot parallelize
2. **Vanishing gradients**: Information from early tokens "fades" over long sequences
3. **Fixed-size bottleneck**: The hidden state must compress all prior information

**The Transformer Solution** (*"Attention Is All You Need"* — Vaswani et al., 2017):

Replace recurrence with **self-attention**, where every token can directly attend to every other token. This enables:
- **Parallel computation**: All positions computed simultaneously
- **Direct connections**: No information bottleneck between distant tokens
- **Learnable attention patterns**: The model learns what to focus on

### 1.2 The Attention Mechanism

**Intuition**: For each token, compute a weighted average of all tokens' representations, where the weights reflect "relevance."

**Mathematical formulation**:

Given input sequence $X \in \mathbb{R}^{n \times d}$, we project to queries, keys, and values:

$$Q = XW_Q \quad \text{(what am I looking for?)}$$
$$K = XW_K \quad \text{(what do I contain?)}$$
$$V = XW_V \quad \text{(what information do I provide?)}$$

Attention weights:

$$A = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)$$

The $\sqrt{d_k}$ scaling prevents the dot products from becoming too large (which would make softmax saturate).

Output:

$$\text{Attention}(Q, K, V) = AV$$

**Multi-head attention**: Run $h$ parallel attention operations with different projections, then concatenate:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W_O$$

where $\text{head}_i = \text{Attention}(QW_Q^i, KW_K^i, VW_V^i)$

**Why multiple heads?** Each head can learn to focus on different types of relationships (syntactic, semantic, positional, etc.). Empirically, this outperforms a single large attention.

### 1.3 Causal Masking for Language Models

For language modeling, we must prevent the model from "cheating" by looking at future tokens. We apply a causal mask:

$$M_{ij} = \begin{cases} 0 & \text{if } i \geq j \\ -\infty & \text{otherwise} \end{cases}$$

$$A = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)$$

This ensures position $i$ only attends to positions $0, 1, \ldots, i$.

### 1.4 Position Information

Self-attention is permutation equivariant—it has no inherent notion of position. We must inject position information.

**Sinusoidal positional encoding** (original Transformer):

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

**Learned positional embeddings** (GPT-2): Train a position embedding matrix $W_{pos} \in \mathbb{R}^{L_{max} \times d}$.

**Rotary Position Embedding (RoPE)** (*RoFormer* — Su et al., 2021): Encode position by rotating query and key vectors. Used by most modern models (LLaMA, DeepSeek, MiniMax).

**Why RoPE became standard**: It enables relative position awareness and generalizes better to longer sequences than learned embeddings.

### 1.5 The Feed-Forward Network

Each transformer block contains a position-wise feed-forward network:

$$\text{FFN}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2$$

**Why GELU over ReLU?** GELU (Gaussian Error Linear Unit) provides smoother gradients and empirically performs better for language models.

**Dimension expansion**: Typically $d_{ff} = 4 \times d_{model}$. This expansion adds capacity for complex transformations.

### 1.6 Layer Normalization

**Pre-norm** (modern standard):
$$x = x + \text{Attention}(\text{LayerNorm}(x))$$
$$x = x + \text{FFN}(\text{LayerNorm}(x))$$

**Post-norm** (original Transformer):
$$x = \text{LayerNorm}(x + \text{Attention}(x))$$
$$x = \text{LayerNorm}(x + \text{FFN}(x))$$

**Why pre-norm became standard**: More stable training, especially for deep models. The residual path remains "clean" (not normalized), preserving gradient flow.

**Reference**: Our implementation in `src/model/gpt.py` uses pre-norm.

### 1.7 Modern Architectural Variations

| Technique | Paper | Used By | Why |
|-----------|-------|---------|-----|
| RoPE | Su et al., 2021 | LLaMA, DeepSeek, MiniMax | Better length generalization |
| SwiGLU | Shazeer, 2020 | LLaMA, DeepSeek | Better than GELU empirically |
| RMSNorm | Zhang & Sennrich, 2019 | LLaMA, DeepSeek | Faster than LayerNorm |
| GQA | Ainslie et al., 2023 | LLaMA-2, MiniMax | Reduce KV cache size |
| MoE | Shazeer et al., 2017 | MiniMax-01 (32 experts) | Scale params without FLOPS |

**MiniMax-01's architecture** (from `research/papers/minimax_01.pdf`):
- 456B total parameters, 45.9B active per token
- Hybrid: 7 lightning attention + 1 softmax attention blocks
- 32 experts with top-2 routing
- This is where the field is heading for scale

---

## Chapter 2: Language Model Training

### 2.1 The Language Modeling Objective

**Task**: Given tokens $x_1, \ldots, x_t$, predict $x_{t+1}$.

**Training objective**: Minimize cross-entropy loss

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(x_t \mid x_1, \ldots, x_{t-1})$$

This is equivalent to maximizing the log-likelihood of the training corpus.

**Why this works**: By predicting the next token, the model must learn:
- Grammar and syntax (what tokens can follow)
- Semantics (what makes sense)
- World knowledge (facts, reasoning patterns)
- Style and tone (how different texts sound)

All of this emerges from the simple next-token objective.

### 2.2 Training Dynamics

**Loss interpretation**:
- Loss $= -\log(P)$ where $P$ is probability assigned to correct token
- If $P = 1/V$ (uniform over vocab $V = 50257$), loss $= \log(V) \approx 10.8$
- Loss of 3.0 → $P \approx 0.05$ (perplexity $\approx 20$)
- Loss of 2.0 → $P \approx 0.14$ (perplexity $\approx 7$)

**What to expect during training** (see `src/training/pretrain.py`):
1. **First few iterations**: Loss drops rapidly from ~10.8 to ~7-8 (learning common tokens)
2. **Middle phase**: Gradual improvement from ~7 to ~4 (learning patterns)
3. **Late phase**: Slow improvement to ~3-3.5 (fine-grained distinctions)

### 2.3 Optimization: AdamW

**Adam** (*Kingma & Ba, 2014*): Maintains moving averages of gradients ($m$) and squared gradients ($v$):

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\theta_t = \theta_{t-1} - \alpha \cdot \frac{m_t}{\sqrt{v_t} + \epsilon}$$

**AdamW** (*Loshchilov & Hutter, 2017*): Decouples weight decay from gradient update:

$$\theta_t = \theta_{t-1} - \alpha \left( \frac{m_t}{\sqrt{v_t} + \epsilon} + \lambda \theta_{t-1} \right)$$

**Why AdamW for LLMs**: The decoupled weight decay provides better regularization, crucial for large models that might overfit.

**Standard hyperparameters**:
- $\beta_1 = 0.9$, $\beta_2 = 0.95$ (GPT-3 values, widely adopted)
- Weight decay $\lambda = 0.1$
- Learning rate: $3 \times 10^{-4}$ for pre-training, $1 \times 10^{-5}$ for fine-tuning

### 2.4 Learning Rate Scheduling

**Warmup + Cosine Decay** (standard for LLMs):

$$\text{lr}(t) = \begin{cases}
\text{lr}_{max} \cdot \frac{t}{T_{warmup}} & \text{if } t < T_{warmup} \\
\text{lr}_{min} + \frac{1}{2}(\text{lr}_{max} - \text{lr}_{min})\left(1 + \cos\left(\pi \cdot \frac{t - T_{warmup}}{T_{total} - T_{warmup}}\right)\right) & \text{otherwise}
\end{cases}$$

**Why warmup?** Early gradients are noisy (random initialization). Large learning rates cause instability. Warmup lets the model "settle" before aggressive updates.

**Why cosine decay?** Smooth decay to a small final LR. The model can make fine-grained adjustments at the end.

### 2.5 Gradient Clipping

$$g = \begin{cases} g \cdot \frac{\text{max\_norm}}{\|g\|} & \text{if } \|g\| > \text{max\_norm} \\ g & \text{otherwise} \end{cases}$$

**Why clip gradients?** Prevents exploding gradients, especially important for transformers with their multiplicative attention mechanism.

**Typical value**: $\text{max\_norm} = 1.0$

### 2.6 Data Considerations

**Pre-training data quality matters enormously**:
- GPT-3: 570GB filtered web text
- LLaMA: 1.4T tokens, heavily deduplicated
- DeepSeek: Emphasis on STEM, code, reasoning data

**Deduplication**: Repeated data causes memorization, not learning. Modern pipelines use MinHash or semantic deduplication.

**Data mixing**: The ratio of different domains affects capabilities. More code → better reasoning. More math → better problem-solving.

**Our setup**: See `scripts/01_prepare_data.py` for data preparation.

---

## Chapter 3: From Completion to Instruction Following

### 3.1 The Problem with Raw Pre-trained Models

A pre-trained LLM is a "completion machine." Given text, it continues plausibly. But:
- It doesn't know when to stop
- It doesn't follow instructions
- It might continue in unexpected directions
- It has no concept of "user" and "assistant" roles

**Example**:
```
Prompt: "What is 2 + 2?"
Raw model: "What is 2 + 3? What is 2 + 4? ..." (continues listing questions)
```

### 3.2 Supervised Fine-Tuning (SFT)

**Solution**: Fine-tune on (instruction, response) pairs.

**Origin**: *"Training language models to follow instructions with human feedback"* — Ouyang et al., 2022 (InstructGPT)

**The format matters**: We need clear delineation between user input and model response:
```
<|user|>
What is 2 + 2?
<|assistant|>
The answer is 4.
```

**Loss masking**: Only compute loss on the assistant's response, not the user's input. The model should learn to generate responses, not echo questions.

**Implementation**: See `src/training/sft.py`

### 3.3 DeepSeek's Cold-Start SFT

**Key insight from DeepSeek-R1**: You don't need massive SFT datasets. A few thousand examples with the right format are sufficient.

**Their format**:
```
<|user|>
[question]
<|assistant|>
<think>
[step-by-step reasoning]
</think>
<answer>[final answer]</answer>
```

**Why this format?**
1. **Explicit reasoning**: The `<think>` tags create a "scratchpad" for reasoning
2. **Extractable answers**: The `<answer>` tags make verification easy (for RL rewards)
3. **Separable components**: You can analyze thinking vs. answering separately

**Cold-start principle**: Use just enough SFT to establish the format. The actual reasoning quality will come from RL.

### 3.4 The Alignment Tax

**Problem**: Fine-tuning can hurt base model capabilities.

**Why?** When you optimize for a narrow distribution (instruction-following), you may lose performance on the broader pre-training distribution.

**Mitigation strategies**:
1. **Low learning rate**: $10^{-5}$ vs $3 \times 10^{-4}$ for pre-training
2. **Few epochs**: 1-3, not 10+
3. **Keep some pre-training data**: Mix in during fine-tuning

**DeepSeek's approach**: Minimal SFT, then use RL to improve. RL can discover better solutions than the SFT data contains.

---

# Part II: Reinforcement Learning for LLMs

## Chapter 4: The RLHF Paradigm

### 4.1 Why RL?

SFT teaches the model to imitate. But imitation has limits:
- **Ceiling effect**: Model can't exceed the quality of training data
- **Distribution mismatch**: Training examples may not cover all cases
- **No exploration**: Model learns one solution per problem

**RL enables**:
- **Exploration**: Try different approaches, keep what works
- **Direct optimization**: Optimize for actual task performance
- **Emergent strategies**: Model can discover solutions not in training data

### 4.2 The Classic RLHF Pipeline

**Original RLHF** (InstructGPT, 2022):

1. **Collect preference data**: Show humans two responses, they pick the better one
2. **Train reward model**: Neural network that predicts human preferences
3. **RL optimization**: Use PPO to optimize policy against reward model

**The Bradley-Terry model** for preferences:

$$P(\text{response}_A \succ \text{response}_B) = \sigma(r(A) - r(B))$$

where $r(\cdot)$ is the reward model and $\sigma$ is the sigmoid function.

**Reward model training**:

$$\mathcal{L}_{RM} = -\log \sigma(r(\text{chosen}) - r(\text{rejected}))$$

### 4.3 Problems with Neural Reward Models

**Reward hacking**: The policy finds inputs that score high on the reward model but aren't actually good.

**Examples**:
- Longer responses (reward model might prefer verbosity)
- Specific phrases that were common in preferred examples
- Exploitation of reward model blind spots

**DeepSeek's insight**: For tasks with verifiable correctness (math, code), skip the reward model entirely. Use rule-based verification.

---

## Chapter 5: GRPO (Group Relative Policy Optimization)

### 5.1 Motivation

**Standard RL problem**: How do you know if a response is good?
- **Absolute rewards**: Require ground truth or reward model
- **Relative rewards**: Compare multiple responses to the same question

**GRPO's insight**: Sample multiple responses per question, rank them within the group.

### 5.2 The Algorithm

**Reference**: `src/training/grpo.py`, *DeepSeek-R1 paper* (Section 2)

**Setup**:
- Question $q$
- Sample $G$ responses from policy: $o_1, \ldots, o_G$
- Compute rewards: $r_1, \ldots, r_G$

**Group-relative advantage**:

$$\hat{A}_i = \frac{r_i - \mu_G}{\sigma_G + \epsilon}$$

where $\mu_G = \frac{1}{G}\sum_{j=1}^G r_j$ and $\sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (r_j - \mu_G)^2}$

**Why normalize by std?**
- Questions have different difficulty levels
- Hard question: all rewards low, but some better than others
- The advantage reflects "how much better than average within this group"

**Policy gradient loss**:

$$\mathcal{L}_{policy} = -\mathbb{E}\left[\hat{A}_i \cdot \log \pi_\theta(o_i \mid q)\right]$$

**KL penalty** (prevents policy drift):

$$\mathcal{L}_{KL} = \beta \cdot D_{KL}(\pi_\theta \| \pi_{ref})$$

**Total loss**:

$$\mathcal{L} = \mathcal{L}_{policy} + \mathcal{L}_{KL}$$

### 5.3 Why GRPO Works

**Compared to standard PPO**:
- **No reward model**: Rewards are rule-based → no reward hacking
- **Group normalization**: Handles varying question difficulty
- **Simpler**: No critic network, no GAE (Generalized Advantage Estimation)

**DeepSeek's hyperparameters** (from paper):
- $G = 16$ samples per question
- Learning rate: $3 \times 10^{-6}$
- KL coefficient $\beta = 0.001$ (very small → allows exploration)
- Temperature: $1.0$ for sampling

**Our config**: See `configs/gpt2_124m.yaml` (rl section)

### 5.4 The KL Trade-off

**High KL coefficient** ($\beta \geq 0.1$):
- Policy stays close to SFT model
- Stable training
- Limited improvement potential

**Low KL coefficient** ($\beta = 0.001$):
- Policy can explore more
- Higher potential gains
- Risk of instability or mode collapse

**DeepSeek's finding**: Very low KL (0.001) works when rewards are reliable (rule-based). The policy can safely explore because rewards won't mislead.

### 5.5 Mathematical Connection to PPO

PPO's clipped objective:

$$\mathcal{L}_{PPO} = \mathbb{E}\left[\min\left(r_t \hat{A}_t, \text{clip}(r_t, 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]$$

where $r_t = \frac{\pi_\theta(a \mid s)}{\pi_{old}(a \mid s)}$ is the importance sampling ratio.

GRPO simplifies by:
1. Using group-relative advantages instead of GAE
2. Using KL penalty instead of clipping (originally)
3. Later versions added clipping for stability

---

## Chapter 6: CISPO and Beyond

### 6.1 The Problem with Clipping

**MiniMax-M1's observation** (*research/papers/minimax_m1.pdf*):

Standard PPO/GRPO clips the policy update:

$$\text{clip}(r_t \cdot \hat{A}_t, 1-\epsilon, 1+\epsilon)$$

When $r_t$ is far from 1 (policy changed a lot), the gradient becomes zero. This is a problem for:
- **Rare but important tokens**: Low probability initially, high importance for reasoning
- **Reflective behaviors**: "Let me verify..." has low initial probability but high reward signal

### 6.2 CISPO: Clipped Importance Sampling Policy Optimization

**Key change**: Clip the importance weight, not the update:

$$\tilde{r}_t = \text{clip}(r_t, 1-\epsilon_{low}, 1+\epsilon_{high})$$

$$\mathcal{L}_{CISPO} = \tilde{r}_t \cdot \hat{A}_t \cdot \log \pi_\theta(\text{token})$$

**Why this helps**:
- Gradient is always non-zero ($\log \pi$ term survives)
- Low-probability tokens can still receive learning signal
- Especially important for emergence of reflective reasoning

**Result**: 2x speedup compared to DAPO (another PPO variant), better preservation of emergent behaviors.

### 6.3 The Research Frontier (as of February 2026)

**The RLVR Paradigm**: The approach used by DeepSeek-R1 and CISPO is now broadly called **RLVR** (Reinforcement Learning with Verifiable Rewards). Instead of asking humans "which answer looks better?", programs and test cases determine "is this answer objectively correct?"

**Key debate (2025-2026)**: Does RLVR truly improve reasoning, or just sampling efficiency?
- **Positive view** ([arXiv:2506.14245](https://arxiv.org/abs/2506.14245)): RLVR promotes deeper reasoning as training progresses—gains extend beyond the inherent Pass@K capabilities of base models
- **Critical view** ([OpenReview](https://openreview.net/forum?id=4OsgYD7em5)): RLVR may not elicit fundamentally new reasoning patterns—revealing a gap between RL's potential and current methods' actual impact

**New evaluation insight**: The standard Pass@K metric is flawed—it credits correct final answers from flawed reasoning. Researchers have introduced **CoT-Pass@K**, which requires both the reasoning path AND final answer to be correct.

**MiniMax-M2.5 (February 2026)**: MiniMax released [M2.5](https://www.minimax.io/news/minimax-m25), extending CISPO to long-horizon agents via their **Forge RL framework**. The model was trained across 200,000+ real-world environments (code repos, browsers, office apps), achieving 80.2% on SWE-Bench Verified.

**Open questions**:
1. **Optimal KL coefficient**: Is there a principled way to choose $\beta$?
2. **Sample efficiency**: Can we achieve same results with fewer samples per question?
3. **Credit assignment**: Which tokens in a response deserve credit?
4. **Scaling laws for RL**: How does RL performance scale with model size?
5. **Does RLVR generalize?**: Extensions to [knowledge-intensive domains](https://openreview.net/forum?id=EVS7SeKBqI) (Med-RLVR) are emerging

**Active research areas**:
- **DPO (Direct Preference Optimization)**: Skip RL, directly optimize preferences
- **Constitutional AI**: Use AI to generate feedback
- **Process Reward Models**: Reward intermediate steps, not just final answers
- **Unsupervised RLVR**: Generate pseudo-answers via "first repeat criterion" (uns-GRPO)

---

## Chapter 7: Reward Design

### 7.1 The Reward Hypothesis

**Claim**: Any task can be formulated as maximizing expected cumulative reward.

**For LLMs**: The reward function defines what "good" means. This is the most critical design decision.

### 7.2 Accuracy Rewards

**Reference**: `src/rewards/math_reward.py`

**For math problems**:

$$r_{accuracy}(\text{response}, \text{ground\_truth}) = \begin{cases} 1.0 & \text{if } \text{extract\_answer}(\text{response}) = \text{ground\_truth} \\ 0.0 & \text{otherwise} \end{cases}$$

**Why binary?**
- **Clear signal**: Model knows exactly when it succeeded
- **No partial credit gaming**: Can't get points for "almost right"
- **DeepSeek's finding**: Partial credit hurts more than helps

### 7.3 Format Rewards

**Reference**: `src/rewards/format_reward.py`

**Purpose**: Maintain the reasoning structure during RL.

$$r_{format}(\text{response}) = 0.25 \cdot \mathbb{1}[\text{<think>}] + 0.25 \cdot \mathbb{1}[\text{</think>}] + 0.25 \cdot \mathbb{1}[\text{<answer>}] + 0.25 \cdot \mathbb{1}[\text{</answer>}]$$

**Why necessary?**
- Without format reward, model might shortcut (output answer without thinking)
- The `<think>` tags ensure reasoning is visible and reinforced

**Trade-off**: Too high → model focuses on format over correctness. Too low → format degrades.

**DeepSeek's weighting**: $w_{accuracy} = 1.0$, $w_{format} \approx 0.1$

### 7.4 Reward Combination

$$r_{total} = w_{accuracy} \cdot r_{accuracy} + w_{format} \cdot r_{format}$$

**Design principles**:
1. **Accuracy dominates**: It's the primary objective
2. **Format is auxiliary**: Prevents degeneration but doesn't override
3. **No learned rewards**: Rule-based = no reward hacking

### 7.5 The Language Consistency Reward (Optional)

DeepSeek also used:

$$r_{language} = \frac{\text{\# tokens in target language}}{\text{\# total tokens}}$$

This prevents the model from switching languages mid-response. We omit this for simplicity.

---

## Chapter 8: Emergent Behaviors

### 8.1 What is Emergence?

**Definition**: Behaviors that appear during training but weren't explicitly programmed or present in training data.

**Classic example**: GPT-3's few-shot learning—no one trained it to learn from examples in the prompt, but it does.

### 8.2 Emergent Reasoning in DeepSeek-R1

**Observed behaviors**:

1. **Self-verification**: Model spontaneously starts saying "Let me check my work..."
   - Not present in SFT data
   - Emerges because verification leads to higher accuracy reward

2. **Strategy adaptation**: Model tries different approaches for different problem types
   - Learned through exploration, not imitation

3. **Response length increase**: Model learns to "think longer" on harder problems
   - RL reward structure (binary accuracy) means extra tokens are "free" if they help

4. **"Aha moments"**: Sudden jumps in reflective reasoning frequency
   - Around mid-training, self-verification suddenly becomes common
   - This is a phase transition, not gradual improvement

### 8.3 Why Does Emergence Happen?

**The optimization landscape view**:
- RL explores the space of possible responses
- Self-verification is a "strategy" that improves accuracy
- Once discovered, it gets reinforced
- Phase transition = strategy spreading through the policy

**Requirements for emergence**:
1. **Expressive model**: Must be capable of the behavior
2. **Sufficient exploration**: Must try the behavior
3. **Appropriate reward**: Must reinforce the behavior
4. **Stable training**: Must not lose the behavior to instability

### 8.4 Monitoring for Emergence

**Metrics to track** (see `scripts/assess.py`):

- Response length: $\bar{L} = \frac{1}{N}\sum_i |\text{tokens}(r_i)|$ (often increases with emergence)
- Verification rate: fraction of responses containing phrases like "let me check"
- Accuracy over time: look for sudden jumps (phase transitions)

---

# Part III: Implementation

## Chapter 9: Codebase Organization

### 9.1 File Reference

| File | Purpose | Key Concepts |
|------|---------|--------------|
| `src/model/gpt.py` | GPT-2 architecture | Attention, FFN, embeddings |
| `src/data/tokenizer.py` | Tokenization | BPE, special tokens |
| `src/data/datasets.py` | Data loading | Memory mapping, batching |
| `src/training/pretrain.py` | Pre-training loop | AdamW, LR scheduling |
| `src/training/sft.py` | Supervised fine-tuning | Loss masking |
| `src/training/grpo.py` | GRPO algorithm | Group advantages, KL penalty |
| `src/rewards/math_reward.py` | Accuracy verification | Answer extraction |
| `src/rewards/format_reward.py` | Format checking | Tag detection |

### 9.2 Configuration Files

| File | Purpose |
|------|---------|
| `configs/small_50m.yaml` | 50M model for pre-training from scratch |
| `configs/gpt2_124m.yaml` | GPT-2 124M for SFT and RL |

### 9.3 Scripts

| Script | Phase | Purpose |
|--------|-------|---------|
| `scripts/01_prepare_data.py` | Setup | Download and preprocess data |
| `scripts/02_train_small.py` | Pre-training | Train 50M model from scratch |
| `scripts/03_train_sft.py` | SFT | Fine-tune GPT-2 on reasoning format |
| `scripts/04_train_rl.py` | RL | GRPO training |
| `scripts/assess.py` | Evaluation | Measure accuracy and emergence |

---

## Chapter 10: Running the Pipeline

### 10.1 Setup

```bash
pip install mlx mlx-lm datasets tiktoken transformers numpy pyyaml tqdm
```

### 10.2 Phase 1: Pre-training (~4-6 hours)

**Purpose**: Understand training dynamics with a small model.

```bash
python scripts/01_prepare_data.py --task pretrain --pretrain-samples 100000
python scripts/02_train_small.py
```

**Expected behavior**:
- Loss: $10.8 \to 7 \to 5 \to 4 \to 3.5$
- Generated text: garbage → semi-coherent → reads like text

### 10.3 Phase 2: SFT (~2-3 hours)

**Purpose**: Inject the reasoning format.

```bash
python scripts/01_prepare_data.py --task sft --sft-samples 1000
python scripts/03_train_sft.py
```

**Success criteria**:
- Model produces `<think>` and `</think>` tags
- Model produces `<answer>` and `</answer>` tags
- Answers often wrong (that's okay—RL will fix)

### 10.4 Phase 3: RL (~8-12 hours)

**Purpose**: Learn to actually solve problems.

```bash
python scripts/01_prepare_data.py --task rl
python scripts/04_train_rl.py
```

**What to monitor**:
- `accuracy_rate`: Should increase ($0.05 \to 0.10 \to 0.15+$)
- `format_rate`: Should stay high ($\approx 1.0$)
- `response_length`: May increase (emergence indicator)

### 10.5 Ablations

```bash
python scripts/04_train_rl.py --ablation accuracy_only
python scripts/04_train_rl.py --ablation low_kl
python scripts/04_train_rl.py --ablations  # Run all
```

### 10.6 Evaluation

```bash
python scripts/assess.py --checkpoint checkpoints/rl/best.npz --verbose
```

---

## Chapter 11: What Success Looks Like

### 11.1 Minimum Success Criteria

1. **Pipeline runs**: All phases complete without error
2. **Format learned**: Model uses proper tags consistently
3. **Non-zero accuracy**: Even 10% is success (GPT-2 base is ~0%)

### 11.2 Bonus: Emergent Behaviors

1. **Response length increased**: Model learned to think longer
2. **Verification appeared**: "Let me check..." without explicit training
3. **Accuracy jumped**: Sudden improvement mid-training

### 11.3 Interpreting Results

| Observation | Interpretation |
|-------------|----------------|
| Format degrades | Format reward too low |
| Accuracy plateaus | KL too high, or need more samples |
| Response length explodes | Possible reward hacking (investigate) |
| Accuracy drops | KL too low, instability |

---

# Part IV: Research Context

## Chapter 12: Evolution Timeline

```
2017  Transformer ("Attention Is All You Need")
       └── Self-attention replaces recurrence

2018  GPT-1 ("Improving Language Understanding by Generative Pre-Training")
       └── Decoder-only pre-training + fine-tuning

2019  GPT-2 ("Language Models are Unsupervised Multitask Learners")
       └── Scale improves zero-shot capabilities

2020  GPT-3 ("Language Models are Few-Shot Learners")
       └── Emergence of in-context learning

2022  InstructGPT ("Training language models to follow instructions with human feedback")
       └── RLHF paradigm established

2023  LLaMA ("LLaMA: Open and Efficient Foundation Language Models")
       └── Open weights, efficient training

2024  Multiple reasoning models emerge
       └── Chain-of-thought, process supervision

2025  DeepSeek-R1 ("Incentivizing Reasoning Capability in LLMs via RL")
 Jan  └── GRPO, rule-based rewards, emergent reasoning

2025  MiniMax-01 ("Scaling Foundation Models with Lightning Attention")
 Jan  └── Hybrid attention for 1M context

2025  MiniMax-M1 ("Scaling Test-Time Compute with Lightning Attention")
 Jun  └── CISPO algorithm, 2x speedup over DAPO

2026  DeepSeek-R1 paper updated (v2)
 Jan  └── Detailed intermediate stages (Dev1-Dev3), expanded RL analysis, 79.8% AIME

2026  MiniMax-M2.5 + Forge framework
 Feb  └── CISPO for long-horizon agents, 80.2% SWE-Bench Verified
```

---

## Chapter 13: Open Research Questions

### 13.1 Scaling RL

**Question**: How does RL improvement scale with:
- Model size?
- Compute budget?
- Number of samples per question?

**Current understanding**: Unclear. DeepSeek showed RL helps at scale, but scaling laws aren't established.

### 13.2 Credit Assignment

**Question**: Which tokens in a response deserve credit for success?

**Current approach**: Entire response gets same reward.

**Research direction**: Process Reward Models that reward intermediate steps.

### 13.3 Reward Hacking at Scale

**Question**: Do rule-based rewards eventually get hacked too?

**Observation**: DeepSeek reports no significant hacking, but this may not hold forever.

### 13.4 Emergence vs. Capability

**Question**: Is emergence a result of:
- Discovery during RL exploration?
- Unlocking latent capabilities from pre-training?
- Something else?

**Implication**: If latent, capability is bounded by pre-training. If discovery, RL has unbounded potential.

### 13.5 Sample Efficiency

**Question**: Can we achieve the same results with fewer samples?

**Current**: 16 samples per question (DeepSeek)

**Research**: Importance sampling, active selection of questions

---

## Chapter 14: Key Papers

### 14.1 Papers in This Repository

Located in `research/papers/`:

1. **deepseek_r1.pdf** — Primary reference for GRPO and emergent reasoning ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948), updated Jan 2026)
2. **minimax_01.pdf** — Hybrid attention architecture at scale
3. **minimax_m1.pdf** — CISPO algorithm and RL improvements ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585))

### 14.2 Essential Background Papers

1. *"Attention Is All You Need"* — Vaswani et al., 2017
2. *"Language Models are Few-Shot Learners"* — Brown et al., 2020
3. *"Training language models to follow instructions with human feedback"* — Ouyang et al., 2022
4. *"Proximal Policy Optimization Algorithms"* — Schulman et al., 2017
5. *"Constitutional AI: Harmlessness from AI Feedback"* — Bai et al., 2022

### 14.3 Recent Work (2025-2026)

- **RLVR analysis**: [*"Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning"*](https://arxiv.org/abs/2506.14245) — arXiv:2506.14245
- **RLVR critique**: [*"Does Reinforcement Learning Really Incentivize Reasoning Capacity Beyond the Base Model?"*](https://openreview.net/forum?id=4OsgYD7em5) — OpenReview
- **MiniMax-M2.5**: [Forge framework for agentic RL](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm) — MiniMax, Feb 2026

### 14.4 Further Reading

- **Process Reward Models**: *"Let's Verify Step by Step"* — Lightman et al., 2023
- **DPO**: *"Direct Preference Optimization"* — Rafailov et al., 2023
- **Scaling Laws**: *"Scaling Laws for Neural Language Models"* — Kaplan et al., 2020

---

## Chapter 15: Summary

### 15.1 What You've Learned

1. **Transformers**: How attention works, why it enables parallelism
2. **Pre-training**: Next-token prediction learns language and knowledge
3. **SFT**: Converts completion models to instruction followers
4. **RLHF/GRPO**: Optimizes for task performance, enables emergence
5. **Reward design**: Binary accuracy + format rewards avoid hacking
6. **Emergence**: Self-verification and longer reasoning appear without explicit training

### 15.2 Key Insights

1. **Simple rewards beat learned rewards** for verifiable tasks
2. **Low KL enables exploration** when rewards are reliable
3. **Group-relative normalization** handles varying difficulty
4. **Emergence requires exploration** + appropriate rewards + stability
5. **Format rewards prevent shortcuts** during RL

### 15.3 The Research Perspective

This tutorial implements the DeepSeek-R1 approach on a small scale. As a researcher, your next steps might be:

1. **Experiment with CISPO** instead of GRPO
2. **Try process reward models** for step-by-step credit
3. **Analyze emergence**: When does it happen? Why?
4. **Scale up**: What changes at 1B, 7B, 70B parameters?
5. **New tasks**: Beyond math—code, logic, planning?

---

## Appendix A: Glossary

| Term | Definition |
|------|------------|
| **Attention** | Mechanism for tokens to "look at" other tokens |
| **GRPO** | Group Relative Policy Optimization (DeepSeek-R1) |
| **CISPO** | Clipped Importance Sampling Policy Optimization (MiniMax-M1) |
| **RLVR** | Reinforcement Learning with Verifiable Rewards — the paradigm of using rule-based verification instead of learned reward models |
| **KL Divergence** | Measure of how different two distributions are: $D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}$ |
| **SFT** | Supervised Fine-Tuning |
| **RLHF** | Reinforcement Learning from Human Feedback |
| **Emergence** | Capabilities appearing without explicit training |
| **Reward hacking** | Exploiting reward function in unintended ways |
| **MoE** | Mixture of Experts (sparse activation) |
| **RoPE** | Rotary Position Embedding |
| **CoT-Pass@K** | Evaluation metric requiring both correct reasoning AND correct answer |

---

## Appendix B: Hardware Notes

From `research/RESEARCH_SUMMARY.md`:

**M4 Max 64GB Feasibility**:
- Dense models: Up to ~1B parameters (training)
- Inference: Up to ~30B parameters (quantized)
- 124M GPT-2: ~2GB VRAM
- 350M: ~6GB VRAM
- 1B: ~16GB (tight)

**Framework**: MLX is 20-30% faster than alternatives on Apple Silicon.

---

*End of tutorial. Good luck with your research!*
