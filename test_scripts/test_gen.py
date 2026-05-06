from src.model.gpt import GPT, GPTConfig     
from src.data.tokenizer import get_tokenizer
from src.training.pretrain import generate_samples
import mlx.core as mx

config = GPTConfig(n_layers=6, n_heads=6, n_embd=384, block_size=512, vocab_size=50257,
dropout=0.1, bias=True)
model = GPT(config)

checkpoint = mx.load('checkpoints/small_50m/final.npz')
model_weights = {k[6:]: v for k, v in checkpoint.items() if k.startswith('model.')}
model.load_weights(list(model_weights.items()))

tokenizer = get_tokenizer()
generate_samples(model, tokenizer, ['Your prompt here'])