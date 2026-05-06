"""
GPT-2 style model implementation in MLX.
Based on nanoGPT architecture, optimized for Apple Silicon.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


@dataclass
class GPTConfig:
    """Configuration for GPT model."""
    n_layers: int = 6
    n_heads: int = 6
    n_embd: int = 384
    block_size: int = 512
    vocab_size: int = 50257  # GPT-2 tokenizer vocab size
    dropout: float = 0.1
    bias: bool = True

    @classmethod
    def from_name(cls, name: str) -> "GPTConfig":
        """Load config from predefined names."""
        configs = {
            "gpt2": GPTConfig(n_layers=12, n_heads=12, n_embd=768, block_size=1024),
            "gpt2-medium": GPTConfig(n_layers=24, n_heads=16, n_embd=1024, block_size=1024),
            "gpt2-large": GPTConfig(n_layers=36, n_heads=20, n_embd=1280, block_size=1024),
            "gpt2-xl": GPTConfig(n_layers=48, n_heads=25, n_embd=1600, block_size=1024),
            "small-50m": GPTConfig(n_layers=6, n_heads=6, n_embd=384, block_size=512),
        }
        return configs[name]


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_heads == 0

        self.n_heads = config.n_heads
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Key, query, value projections for all heads, combined
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.block_size = config.block_size

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        B, T, C = x.shape

        # Calculate query, key, values
        qkv = self.c_attn(x)
        q, k, v = mx.split(qkv, 3, axis=-1)

        # Reshape for multi-head attention
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Attention scores
        att = (q @ k.transpose(0, 1, 3, 2)) * self.scale

        # Causal mask
        if mask is None:
            mask = mx.triu(mx.full((T, T), float("-inf")), k=1)
        att = att + mask

        # Softmax and dropout
        att = mx.softmax(att, axis=-1)
        att = self.attn_dropout(att)

        # Apply attention to values
        y = att @ v
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)

        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Feed-forward network with GELU activation."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.c_fc(x)
        x = nn.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm architecture."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        x = x + self.attn(self.ln_1(x), mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """GPT Language Model."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Token and position embeddings
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = [TransformerBlock(config) for _ in range(config.n_layers)]

        # Final layer norm
        self.ln_f = nn.LayerNorm(config.n_embd)

        # Output projection (weight tied with embeddings)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.wte.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small random values."""
        # Initialize embeddings
        std = 0.02
        self.wte.weight = mx.random.normal(self.wte.weight.shape) * std
        self.wpe.weight = mx.random.normal(self.wpe.weight.shape) * std

        # Initialize transformer blocks
        for block in self.blocks:
            # Attention layers
            block.attn.c_attn.weight = mx.random.normal(block.attn.c_attn.weight.shape) * std
            if block.attn.c_attn.bias is not None:
                block.attn.c_attn.bias = mx.zeros(block.attn.c_attn.bias.shape)

            block.attn.c_proj.weight = mx.random.normal(block.attn.c_proj.weight.shape) * std * (1.0 / math.sqrt(2 * self.config.n_layers))
            if block.attn.c_proj.bias is not None:
                block.attn.c_proj.bias = mx.zeros(block.attn.c_proj.bias.shape)

            # MLP layers
            block.mlp.c_fc.weight = mx.random.normal(block.mlp.c_fc.weight.shape) * std
            if block.mlp.c_fc.bias is not None:
                block.mlp.c_fc.bias = mx.zeros(block.mlp.c_fc.bias.shape)

            block.mlp.c_proj.weight = mx.random.normal(block.mlp.c_proj.weight.shape) * std * (1.0 / math.sqrt(2 * self.config.n_layers))
            if block.mlp.c_proj.bias is not None:
                block.mlp.c_proj.bias = mx.zeros(block.mlp.c_proj.bias.shape)

        # lm_head shares weights with wte (already initialized via weight tying at line 148)

    def __call__(
        self,
        idx: mx.array,
        targets: Optional[mx.array] = None
    ) -> Tuple[mx.array, Optional[mx.array]]:
        """
        Forward pass.

        Args:
            idx: Input token indices, shape (B, T)
            targets: Target token indices for loss computation, shape (B, T)

        Returns:
            logits: Output logits, shape (B, T, vocab_size)
            loss: Cross-entropy loss if targets provided, else None
        """
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        # Get embeddings
        pos = mx.arange(0, T)
        tok_emb = self.wte(idx)  # (B, T, n_embd)
        pos_emb = self.wpe(pos)  # (T, n_embd)
        x = self.drop(tok_emb + pos_emb)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm and output projection
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy
            logits_flat = logits.reshape(-1, logits.shape[-1])
            targets_flat = targets.reshape(-1)
            loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction='mean')

        return logits, loss

    def generate(
        self,
        idx: mx.array,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_tokens: Optional[list] = None,
    ) -> mx.array:
        """
        Generate tokens autoregressively.

        Args:
            idx: Input token indices, shape (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling threshold
            stop_tokens: List of token IDs to stop generation

        Returns:
            Generated token indices, shape (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop to block size
            idx_cond = idx if idx.shape[1] <= self.config.block_size else idx[:, -self.config.block_size:]

            # Forward pass
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Apply top-k filtering
            if top_k is not None:
                v = mx.topk(logits, min(top_k, logits.shape[-1]))
                logits = mx.where(logits < v[:, -1:], float('-inf'), logits)

            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits = mx.sort(logits, axis=-1)[:, ::-1]
                sorted_probs = mx.softmax(sorted_logits, axis=-1)
                cumulative_probs = mx.cumsum(sorted_probs, axis=-1)

                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift to keep first token above threshold
                sorted_indices_to_remove = mx.concatenate([
                    mx.zeros((sorted_indices_to_remove.shape[0], 1), dtype=mx.bool_),
                    sorted_indices_to_remove[:, :-1]
                ], axis=-1)

                logits = mx.where(sorted_indices_to_remove, float('-inf'), sorted_logits)

            # Sample from distribution
            probs = mx.softmax(logits, axis=-1)
            idx_next = mx.random.categorical(mx.log(probs + 1e-10), axis=-1)
            idx_next = idx_next.reshape(-1, 1)

            # Append to sequence
            idx = mx.concatenate([idx, idx_next], axis=1)

            # Check for stop tokens
            if stop_tokens is not None:
                if int(idx_next[0, 0]) in stop_tokens:
                    break

        return idx

    def num_parameters(self) -> int:
        """Return total number of parameters."""
        def count_params(d):
            """Recursively count parameters in nested dict."""
            total = 0
            for v in d.values():
                if isinstance(v, dict):
                    total += count_params(v)
                elif isinstance(v, mx.array):
                    total += v.size
            return total
        return count_params(self.parameters())


def create_model(config: GPTConfig) -> GPT:
    """Create a GPT model from config."""
    return GPT(config)


def load_pretrained_gpt2(model_name: str = "gpt2") -> Tuple[GPT, dict]:
    """
    Load pretrained GPT-2 weights from HuggingFace.

    Args:
        model_name: One of "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"

    Returns:
        model: GPT model with loaded weights
        config_dict: Model configuration dictionary
    """
    from transformers import GPT2LMHeadModel

    # Load HuggingFace model
    hf_model = GPT2LMHeadModel.from_pretrained(model_name)
    hf_config = hf_model.config

    # Create our model with matching config
    config = GPTConfig(
        n_layers=hf_config.n_layer,
        n_heads=hf_config.n_head,
        n_embd=hf_config.n_embd,
        block_size=hf_config.n_positions,
        vocab_size=hf_config.vocab_size,
        dropout=hf_config.attn_pdrop,
        bias=True,
    )
    model = GPT(config)

    # Copy weights from HuggingFace model
    sd_hf = hf_model.state_dict()

    # Map weight names and convert to MLX arrays
    model.wte.weight = mx.array(sd_hf['transformer.wte.weight'].numpy())
    model.wpe.weight = mx.array(sd_hf['transformer.wpe.weight'].numpy())

    for i, block in enumerate(model.blocks):
        # Attention
        block.ln_1.weight = mx.array(sd_hf[f'transformer.h.{i}.ln_1.weight'].numpy())
        block.ln_1.bias = mx.array(sd_hf[f'transformer.h.{i}.ln_1.bias'].numpy())

        # c_attn: combined qkv projection
        block.attn.c_attn.weight = mx.array(sd_hf[f'transformer.h.{i}.attn.c_attn.weight'].numpy().T)
        block.attn.c_attn.bias = mx.array(sd_hf[f'transformer.h.{i}.attn.c_attn.bias'].numpy())

        # c_proj: output projection
        block.attn.c_proj.weight = mx.array(sd_hf[f'transformer.h.{i}.attn.c_proj.weight'].numpy().T)
        block.attn.c_proj.bias = mx.array(sd_hf[f'transformer.h.{i}.attn.c_proj.bias'].numpy())

        # MLP
        block.ln_2.weight = mx.array(sd_hf[f'transformer.h.{i}.ln_2.weight'].numpy())
        block.ln_2.bias = mx.array(sd_hf[f'transformer.h.{i}.ln_2.bias'].numpy())

        block.mlp.c_fc.weight = mx.array(sd_hf[f'transformer.h.{i}.mlp.c_fc.weight'].numpy().T)
        block.mlp.c_fc.bias = mx.array(sd_hf[f'transformer.h.{i}.mlp.c_fc.bias'].numpy())

        block.mlp.c_proj.weight = mx.array(sd_hf[f'transformer.h.{i}.mlp.c_proj.weight'].numpy().T)
        block.mlp.c_proj.bias = mx.array(sd_hf[f'transformer.h.{i}.mlp.c_proj.bias'].numpy())

    # Final layer norm
    model.ln_f.weight = mx.array(sd_hf['transformer.ln_f.weight'].numpy())
    model.ln_f.bias = mx.array(sd_hf['transformer.ln_f.bias'].numpy())

    # lm_head shares weights with wte
    model.lm_head.weight = model.wte.weight

    return model, config.__dict__


if __name__ == "__main__":
    # Test model creation and forward pass
    config = GPTConfig.from_name("small-50m")
    model = GPT(config)

    print(f"Model config: {config}")
    print(f"Number of parameters: {model.num_parameters():,}")

    # Test forward pass
    B, T = 2, 64
    idx = mx.random.randint(0, config.vocab_size, (B, T))
    targets = mx.random.randint(0, config.vocab_size, (B, T))

    logits, loss = model(idx, targets)
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    # Test generation
    prompt = mx.array([[1, 2, 3, 4, 5]])
    generated = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=40)
    print(f"Generated shape: {generated.shape}")
