import mlx.core as mx

# Check MLX version
print(f"MLX version: {mx.__version__}")

# Check default device (should be 'gpu' on Apple Silicon)
print(f"Default device: {mx.default_device()}")