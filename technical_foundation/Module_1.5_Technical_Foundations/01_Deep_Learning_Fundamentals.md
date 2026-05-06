# Module 1.5.1: Deep Learning Fundamentals

**Duration:** 60 minutes | **Prerequisites:** None

---

## Core Concepts

> This module establishes the mathematical and conceptual foundation you need before understanding distributed training, DiLoCo, and Prime Intellect's technical innovations. Master these fundamentals—they are the load-bearing pillars for everything that follows.

**What you'll learn:**
- How neural networks transform inputs into outputs through layers of weights
- The mechanics of backpropagation and gradient computation
- Why different optimizers exist and when to use each
- The specific optimizers (AdamW, Nesterov SGD) that power DiLoCo

---

## Section 1: Neural Network Architecture — Layers, Weights, and Activations

### The Building Blocks

A neural network is, at its core, a function approximator built from simple components stacked together.

**Neurons** are the atomic unit. Each neuron:
1. Receives inputs (numbers)
2. Multiplies each input by a **weight**
3. Adds a **bias** term
4. Applies an **activation function**
5. Outputs a single number

**Layers** group neurons together:
- **Input layer**: Raw data enters here (e.g., token embeddings)
- **Hidden layers**: Transform representations through successive computations
- **Output layer**: Produces final predictions (e.g., probability distribution over vocabulary)

### Weights and Parameters

**Weights** are the learnable numbers that determine how inputs combine. Think of them as "importance multipliers"—a weight of 2.0 means that input matters twice as much as one with weight 1.0.

**Biases** are learnable offsets added after the weighted sum. They shift the activation threshold.

**Parameters** = total count of all weights + all biases in the network.

```
Parameter count example:
- Layer with 1024 inputs → 4096 outputs
- Weights: 1024 × 4096 = 4,194,304
- Biases: 4096
- Total: 4,198,400 parameters (~4.2M)
```

A 10B parameter model has 10 billion of these learnable numbers. At float32 precision (4 bytes each), that's 40 GB just for the weights.

### The Matrix Multiplication View

Here's the key insight: **a layer is just a matrix multiplication**.

```
Output = Activation(Input × Weight_Matrix + Bias)

Where:
- Input: [batch_size, input_dim]
- Weight: [input_dim, output_dim]
- Output: [batch_size, output_dim]
```

**Analogy:** Imagine a neural network as a series of rooms. Each room has a control panel (weight matrix) that transforms whatever signal enters. The signal passes through room after room, getting reshaped at each stage, until it emerges as a prediction.

### Activation Functions: Why Non-Linearity Matters

Without activation functions, stacking layers would be pointless—multiple matrix multiplications collapse into a single matrix multiplication. You'd have an expensive linear regression.

**Activation functions introduce non-linearity**, allowing the network to learn complex, curved decision boundaries.

| Activation | Formula | Properties | Usage |
|------------|---------|------------|-------|
| **ReLU** | max(0, x) | Simple, sparse, can "die" | Older architectures |
| **GELU** | x × Φ(x) | Smooth, probabilistic | GPT, BERT, modern LLMs |
| **Sigmoid** | 1/(1+e^(-x)) | Squashes to (0,1) | Binary gates, old networks |
| **SiLU/Swish** | x × σ(x) | Smooth, self-gated | LLaMA, newer models |

**GELU** (Gaussian Error Linear Unit) dominates modern LLMs because it's smooth everywhere (good for gradients) and has a probabilistic interpretation (multiply input by probability of being positive under Gaussian).

**Analogy:** Activation functions are "kinks" in the transformation. Without them, you're doing linear algebra. With them, you're sculpting curved surfaces that can fit any shape.

---

## Section 2: Forward Pass and Backward Pass (Backpropagation)

### The Forward Pass

Training happens in two phases. The **forward pass** computes predictions:

```
1. Input data enters the network
2. Each layer transforms the data: output = activation(input × weights + bias)
3. Final layer produces predictions (e.g., logits over vocabulary)
4. Loss function compares predictions to ground truth
5. Loss value = single number measuring "how wrong" the prediction is
```

For language models, the forward pass processes tokens and predicts the next token at each position.

### Loss Functions

The **loss function** quantifies prediction error. It's the number we're trying to minimize.

**Cross-entropy loss** dominates language modeling:

```
Loss = -log P(correct_token)

If model assigns:
- 90% probability to correct token → loss = -log(0.9) = 0.105
- 10% probability to correct token → loss = -log(0.1) = 2.303
- 1% probability to correct token  → loss = -log(0.01) = 4.605
```

Lower probability = higher loss = stronger learning signal. The model gets heavily penalized for confident wrong answers.

### The Backward Pass (Backpropagation)

Here's where learning happens. The **backward pass** computes how to adjust each weight to reduce the loss.

The core insight: **the chain rule from calculus**.

```
∂loss/∂weight = ∂loss/∂output × ∂output/∂input × ∂input/∂weight
```

We start at the loss and work backward through each layer, computing:
- How much did this layer's output affect the loss?
- How much did this layer's input affect its output?
- How much did each weight affect the input?

**Gradients** are the result: for every weight in the network, we get a number indicating:
- **Direction**: Should this weight increase or decrease?
- **Magnitude**: How much does this weight affect the loss?

```
Gradient properties:
- Shape: Exactly same shape as weight tensor
- Meaning: ∂loss/∂weight for each weight
- Sign: Positive = increasing weight increases loss
        Negative = increasing weight decreases loss
```

**Analogy: Rolling a ball downhill in fog.**

You're standing on a hilly landscape (the loss surface), and you can't see far (high dimensions). The gradient is like feeling which direction slopes downward at your feet. You take a step in that direction, feel again, step again. Eventually, you reach a valley (low loss).

### Memory Implications

The backward pass requires storing intermediate activations from the forward pass. For a 10B model:
- Weights: ~20 GB (bf16)
- Gradients: ~20 GB (same shape as weights)
- Activations: Variable, often 10-100+ GB depending on batch size and sequence length
- Optimizer states: 40-80 GB (Adam stores m and v for each parameter)

This is why training requires far more memory than inference.

---

## Section 3: Gradient Descent — The Update Rule

Once we have gradients, we update weights:

```
θ_new = θ_old - learning_rate × ∇loss(θ)
```

Where:
- **θ** = weights (parameters)
- **∇loss(θ)** = gradient of loss with respect to θ
- **learning_rate (lr)** = step size

The minus sign matters: gradients point toward steepest *increase* in loss, so we go the opposite direction.

### Learning Rate: The Most Important Hyperparameter

The **learning rate** controls how big each step is.

| Learning Rate | Behavior |
|---------------|----------|
| Too high (1e-1) | Overshoots valleys, diverges, loss explodes |
| Too low (1e-6) | Crawls slowly, may never converge |
| Just right (1e-4 to 1e-3) | Steady progress toward minimum |

**Typical LLM learning rates:** 1e-4 to 1e-3 (peak), with warmup and decay.

**Analogy:** Learning rate is your stride length while walking blindfolded downhill. Too big and you overstep and stumble. Too small and you'll be walking for days.

---

## Section 4: Optimizers — How to Descend Smarter

Vanilla gradient descent has problems: it's noisy, oscillates in ravines, and treats all parameters equally. **Optimizers** are algorithms that improve on basic gradient descent.

### SGD (Stochastic Gradient Descent)

The baseline:

```
θ = θ - lr × g
```

Where g = gradient computed on a mini-batch (subset of data).

**"Stochastic"** because each batch gives a slightly different gradient estimate. This noise helps escape shallow local minima but causes oscillation.

### Momentum

**Momentum** adds velocity. Instead of stepping purely based on current gradient, accumulate a running average:

```
v = β × v + g          # Update velocity
θ = θ - lr × v         # Step using velocity
```

Where **β = 0.9** (typical). This means:
- Current gradient contributes 10%
- Historical velocity contributes 90%
- Signal accumulates over approximately 1/(1-β) = 10 steps

**Why it works:** Consistent gradient directions build up speed. Oscillating directions cancel out. The ball rolls faster on straightaways and dampens on curves.

**Analogy:** Push a shopping cart. Each push adds to its momentum. If you push consistently in one direction, it accelerates. If you push back and forth, the movements cancel.

### Nesterov Momentum (Critical for DiLoCo)

**Nesterov Accelerated Gradient (NAG)** adds "lookahead":

```
v = β × v + ∇loss(θ - lr × β × v)    # Gradient at lookahead position
θ = θ - lr × v
```

The key difference: compute the gradient at where momentum *would* take you, not where you are now.

**Why it's better:** If momentum is carrying you toward a cliff (overshoot), Nesterov "looks ahead" and sees the upslope, applying corrective gradient before you overshoot.

**This matters for DiLoCo:** The outer optimizer uses Nesterov momentum because it only updates every H steps (500-1000 typically). It needs to make each update count, and Nesterov's corrective property prevents expensive overshooting.

### Adam: Adaptive Moment Estimation

**Adam** tracks two running averages:

```
m = β₁ × m + (1 - β₁) × g           # First moment (momentum)
v = β₂ × v + (1 - β₂) × g²          # Second moment (squared gradients)

m̂ = m / (1 - β₁^t)                   # Bias correction
v̂ = v / (1 - β₂^t)                   # Bias correction

θ = θ - lr × m̂ / (√v̂ + ε)
```

**Hyperparameters:**
- **β₁ = 0.9**: First moment decay (momentum-like)
- **β₂ = 0.999**: Second moment decay (adapts learning rate)
- **ε = 1e-8**: Prevents division by zero

**What Adam does:**
1. **Momentum** (m): Smooths gradient direction
2. **Adaptive learning rate** (v): Parameters with large gradients get smaller effective learning rates, and vice versa
3. **Bias correction**: Accounts for initialization at zero

**Why Adam dominates:** It works well out-of-the-box across tasks. Each parameter gets its own effective learning rate, automatically handling the fact that some weights need bigger updates than others.

### AdamW: The Industry Standard (DiLoCo Inner Optimizer)

**AdamW** fixes a subtle bug in Adam's weight decay:

```
# Original Adam with L2 regularization (wrong):
g = g + λ × θ                        # Add regularization to gradient
θ = θ - lr × m̂ / (√v̂ + ε)

# AdamW with decoupled weight decay (correct):
θ = θ - lr × (m̂ / (√v̂ + ε) + λ × θ)
```

**The problem:** In original Adam, L2 regularization gets scaled by the adaptive learning rate. Parameters with small gradients get weak regularization; parameters with large gradients get strong regularization. This isn't what we want.

**AdamW decouples weight decay** from the gradient-based update. Every parameter shrinks by the same proportion (λ × θ) regardless of its gradient history.

**Weight decay λ:** Typically 0.01-0.1. Acts as regularization—prevents weights from growing too large.

**This matters for DiLoCo:** The inner optimizer (running on each worker) uses AdamW because it's the proven workhorse for LLM training.

---

## Section 5: Learning Rate Schedules

A constant learning rate is suboptimal. **Learning rate schedules** vary lr over training:

### Linear Warmup

```
For step t in [0, warmup_steps]:
    lr(t) = peak_lr × (t / warmup_steps)
```

**Why warmup?** Early in training, weights are random. Large gradients + large learning rate = chaos. Starting small and ramping up lets the model "settle" before aggressive updates.

**Typical warmup:** 1,000-10,000 steps (1-5% of total training).

### Cosine Decay

```
For step t after warmup:
    lr(t) = min_lr + 0.5 × (peak_lr - min_lr) × (1 + cos(π × t / T))
```

Learning rate follows a cosine curve from peak down to near-zero.

**Why cosine?** Smooth decay, spends more time at moderate learning rates than linear decay, empirically works well for LLMs.

### WarmupCosine (Standard LLM Schedule)

```
┌─────────────────────────────────────────────────────────────┐
│ lr                                                          │
│  ↑     ╱\                                                   │
│  │    /  \                                                  │
│  │   /    \                                                 │
│  │  /      \____                                            │
│  │ /            \____                                       │
│  │/                  \________                              │
│  └────────────────────────────────────────────────→ steps   │
│   │warmup│         cosine decay                             │
└─────────────────────────────────────────────────────────────┘
```

**Typical LLM schedule:**
- Warmup: 2,000 steps to peak lr = 3e-4
- Cosine decay: From peak to min_lr = 3e-5 over remaining training
- Total steps: 100,000 - 1,000,000+ depending on model/data

---

## Section 6: Hard Numbers Reference Table

| Concept | Hard Number | Context |
|---------|-------------|---------|
| 10B model weights | 40 GB (float32), 20 GB (bf16) | Memory calculation |
| Gradient tensor size | Same as weight tensor | Must store ∂loss/∂w for every weight |
| Adam memory overhead | 2× model size | Stores m and v for each parameter |
| Adam β₁ | 0.9 | First moment decay |
| Adam β₂ | 0.999 | Second moment decay |
| Adam ε | 1e-8 | Numerical stability |
| Momentum β | 0.9 | Accumulates over ~10 steps |
| Nesterov β | 0.9 | Standard for outer optimizers |
| Typical peak learning rate | 1e-4 to 3e-4 | Large LLM training |
| Typical min learning rate | 1e-5 to 3e-5 | ~10× lower than peak |
| Weight decay (AdamW) | 0.01 - 0.1 | Standard regularization |
| Warmup steps | 1,000 - 10,000 | 1-5% of total training |
| Cross-entropy loss (good) | 2.0 - 3.5 | Typical converged LLM |
| Cross-entropy loss (random) | ~10-11 | log(vocab_size) for 50k vocab |

---

## Section 7: Connection to Prime Intellect and DiLoCo

Everything in this module directly enables understanding Prime Intellect's core innovation.

### DiLoCo's Two-Level Optimization

**DiLoCo** (Distributed Low-Communication) uses a nested optimizer structure:

```
┌─────────────────────────────────────────────────────────────┐
│                    OUTER OPTIMIZER                          │
│                   (Nesterov Momentum)                       │
│         Synchronizes across all workers every H steps       │
│                                                             │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│   │   Worker 1  │  │   Worker 2  │  │   Worker K  │        │
│   │  ─────────  │  │  ─────────  │  │  ─────────  │        │
│   │    INNER    │  │    INNER    │  │    INNER    │        │
│   │  OPTIMIZER  │  │  OPTIMIZER  │  │  OPTIMIZER  │        │
│   │   (AdamW)   │  │   (AdamW)   │  │   (AdamW)   │        │
│   │             │  │             │  │             │        │
│   │ H local     │  │ H local     │  │ H local     │        │
│   │ steps       │  │ steps       │  │ steps       │        │
│   └─────────────┘  └─────────────┘  └─────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

**Inner optimizer (AdamW):**
- Each worker trains locally for H steps (typically 500)
- Uses AdamW with standard hyperparameters
- Accumulates a "pseudo-gradient": Δθ = θ_after - θ_before

**Outer optimizer (Nesterov Momentum):**
- Averages pseudo-gradients across all workers
- Applies single Nesterov momentum update to global model
- Workers download updated global model and continue

### Why These Specific Optimizers?

**AdamW for inner:** Workers need to make significant local progress in H steps. AdamW's adaptive learning rates handle diverse parameter scales well, making local training stable and efficient.

**Nesterov for outer:** The outer optimizer only updates every H steps—it must be conservative and accurate. Nesterov's lookahead property prevents overshooting, critical when you only get one shot every 500 steps.

### The "Pseudo-Gradient" Concept

In DiLoCo, workers don't send gradients—they send the accumulated weight change from H steps of training:

```
pseudo_gradient = θ_local_after_H_steps - θ_global_before
```

This is equivalent to a highly smoothed, momentum-enriched gradient estimate. Understanding that this delta encapsulates H AdamW updates explains why DiLoCo can afford such infrequent synchronization.

---

## Summary

You now understand the computational pipeline underlying all neural network training:

1. **Forward pass**: Input → Layers (matrix multiply + activation) → Prediction → Loss
2. **Backward pass**: Chain rule computes ∂loss/∂weight for all weights
3. **Optimizer update**: Adjust weights to reduce loss using gradient information
4. **Learning rate schedule**: Warmup → peak → decay for stable training

**Key optimizers to remember:**
- **SGD + Momentum**: Accumulates velocity, smoother than vanilla SGD
- **Nesterov Momentum**: Lookahead gradient, corrects before overshooting → DiLoCo outer optimizer
- **Adam**: Adaptive per-parameter learning rates, first and second moment tracking
- **AdamW**: Decoupled weight decay, industry standard → DiLoCo inner optimizer

This foundation prepares you for:
- **Module 1**: Understanding why centralized training with frequent synchronization is a bottleneck
- **Module 2**: Grasping how DiLoCo's two-level optimization enables decentralized training with 500× less communication

The mathematics you've learned here—gradient computation, momentum accumulation, adaptive learning rates—are not academic abstractions. They are the exact mechanisms running inside every DiLoCo worker and orchestrating global synchronization in Prime Intellect's distributed training infrastructure.
