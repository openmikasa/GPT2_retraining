import mlx.core as mx

# Create a tensor on GPU
a = mx.array([1.0, 2.0, 3.0, 4.0, 5.0])
b = mx.array([5.0, 4.0, 3.0, 2.0, 1.0])

# Perform GPU computation
c = a * b + mx.sin(a)

# Force evaluation (MLX uses lazy evaluation)
mx.synchronize()

print(f"Input a: {a}")
print(f"Input b: {b}")
print(f"Result c = a * b + sin(a): {c}")
print(f"\nGPU computation successful!")