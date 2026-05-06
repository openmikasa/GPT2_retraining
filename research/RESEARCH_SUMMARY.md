# LLM Training Research Summary

## Papers Downloaded
1. **DeepSeek-R1** (Jan 2025) - `papers/deepseek_r1.pdf`
2. **MiniMax-01** (Jan 2025) - `papers/minimax_01.pdf`
3. **MiniMax-M1** (Jun 2025) - `papers/minimax_m1.pdf`
4. **MiniMax-M2.1** (Dec 2025) - No formal paper, 229B sparse MoE

---

## Key Insights from DeepSeek-R1

### Training Pipeline
1. **DeepSeek-R1-Zero**: Pure RL without SFT (Supervised Fine-Tuning)
   - Uses GRPO (Group Relative Policy Optimization)
   - Rewards: Accuracy + Format only
   - Key insight: No neural reward models to avoid reward hacking

2. **DeepSeek-R1**: Multi-stage pipeline
   - Stage 1: Cold-start SFT with ~thousands of human-aligned thinking examples
   - Stage 2: First RL stage (reasoning only)
   - Stage 3: Rejection sampling + SFT (reasoning + non-reasoning data)
   - Stage 4: Second RL stage (diverse prompts + preference rewards)

### GRPO Algorithm
```
For each question q:
1. Sample G outputs from policy
2. Compute group-relative advantage: A_i = (r_i - mean(rewards)) / std(rewards)
3. Optimize with clipped PPO-style objective + KL penalty
```

Key hyperparameters:
- Learning rate: 3e-6
- KL coefficient: 0.001
- Temperature: 1.0 for rollout
- 16 samples per question
- Max length: 32K tokens initially, 65K later
- Batch size: 512 (32 questions × 16 samples)

### Reward Design
- **Accuracy reward**: Rule-based verification (math, code)
- **Format reward**: Enforce <think>...</think> and <answer>...</answer> tags
- **Language consistency reward**: Proportion of target language words
- NO neural reward models for reasoning tasks (susceptible to reward hacking)

### Emergent Behaviors
- Self-reflection and verification
- "Aha moments" - sudden increase in reflective reasoning
- Dynamic strategy adaptation
- Response length naturally increases during training

---

## Key Insights from MiniMax-01

### Lightning Attention Architecture
- Hybrid architecture: 7 transnormer blocks (linear attention) + 1 transformer block (softmax attention)
- Total: 80 layers
- 456B total parameters, 45.9B activated per token
- 32 experts with top-2 routing
- Context window: 1M tokens training, 4M inference

### Key Innovations
- Lightning attention: I/O-aware linear attention implementation
- Mixture of Experts (MoE) for scalability
- Global router for load balancing
- DeepNorm for stability
- Varlen ring attention for unlimited context expansion

### Architecture Specs
- Hidden size: 6144
- 64 attention heads, 128 head dimension
- GQA with group size 8
- RoPE with base frequency 10,000
- FFN hidden dimension: 9216 per expert

---

## Key Insights from MiniMax-M1

### CISPO Algorithm (New RL Method)
Key innovation: Clips importance sampling weights instead of token updates

```python
# CISPO clips the IS weight instead of the update
r_clipped = clip(r_i,t, 1 - eps_low, 1 + eps_high)
loss = r_clipped * advantage * log(pi(token))
```

Benefits:
- Preserves gradients from all tokens
- 2x speedup compared to DAPO
- Better for tokens with reflective behaviors (low probability, high importance)

### Training Pipeline
1. **Continual Pre-training**: 7.5T tokens on reasoning-intensive corpus
2. **SFT Cold-start**: Inject CoT patterns, 60% math/coding data
3. **Large-scale RL**: Using CISPO with diverse problems

### RL Training Details
- 512 H800 GPUs
- 3 weeks training
- Cost: ~$534,700
- 40K and 80K thinking budget versions

### Challenges & Solutions
- Precision mismatch between training/inference kernels
- Solution: FP32 precision for LM output head
- Gradient explosion in long context - use smoother context extension

---

## Key Insights from MiniMax-M2.1

### Model Specs
- 229B total parameters
- ~10B active parameters per token (sparse MoE)
- Optimized for coding, tool use, instruction following

### Key Features
- "Interleaved Thinking" approach
- Multi-language programming support
- Agentic capabilities focus

### Training (Limited Details)
- WebExplorer paper (arXiv 2509.06501) referenced
- Evolved data synthesis for web agent training

---

## What to Extract for Our LLM Build

### Phase 1: Pre-training (nanoGPT/nanochat base)
- Start with GPT-2 architecture
- Use nanoGPT for simple implementation
- Target: ~124M to ~350M parameters (trainable on M4 Max)

### Phase 2: Continued Pre-training
- Curate reasoning-intensive corpus
- Increase STEM, code, reasoning data proportion
- Semantic deduplication for QA data

### Phase 3: SFT Cold-start
- Inject Chain-of-Thought patterns
- Use <think>...</think> and <answer>...</answer> format
- Focus on reflection-based reasoning

### Phase 4: Reinforcement Learning
- Use GRPO or CISPO algorithm
- Rule-based rewards for verifiable tasks
- Format rewards for structure
- Avoid neural reward models initially

### Phase 5: Alignment & Distillation
- Second RL stage with preference data
- Optional: Distill from larger models

---

## Hardware Constraints (M4 Max 64GB)

### Feasible Model Sizes
- Dense models: Up to ~1B parameters in FP16 (training)
- Inference: Up to ~30B parameters quantized

### Framework Recommendations
- **MLX**: Apple's native framework, 20-30% faster than llama.cpp
- **PyTorch MPS**: Fallback, but less optimized for training
- Use mixed precision (BF16/FP16 where possible)

### Memory Estimation
- 124M model: ~2GB VRAM for training
- 350M model: ~6GB VRAM for training
- 1B model: ~16GB VRAM for training (tight fit)

### References
- nanoGPT: https://github.com/karpathy/nanoGPT
- nanochat: https://github.com/karpathy/nanochat
- nanoGPT MLX port: https://github.com/vithursant/nanoGPT_mlx
