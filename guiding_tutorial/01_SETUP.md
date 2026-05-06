# Step 1: Environment Setup

## What You'll Learn

In this setup guide, you will:

- Install Python dependencies required for MLX-based LLM training
- Verify that MLX is correctly installed and can access your GPU
- Confirm your environment is ready for the training pipeline
- Run a simple test to validate GPU computation

## Prerequisites

- **Operating System**: macOS with Apple Silicon (M1, M2, M3, or M4 series)
- **Python**: Version 3.10 or later
- **Package Manager**: pip (comes with Python)
- **Disk Space**: At least 10GB free for models and datasets

## Estimated Time: 15-30 minutes

---

## Step 1.1: Create a Virtual Environment (Recommended)

Creating a virtual environment keeps your project dependencies isolated:

```bash
# Navigate to your project directory
cd /path/to/RL_training

# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate
```

You should see `(venv)` appear in your terminal prompt, indicating the environment is active.

---

## Step 1.2: Install Required Packages

Install all necessary Python packages using pip:

```bash
pip install mlx mlx-lm datasets tiktoken transformers numpy pyyaml tqdm
```

### Package Overview

| Package | Purpose |
|---------|---------|
| `mlx` | Apple's ML framework optimized for Apple Silicon |
| `mlx-lm` | MLX utilities for language model training |
| `datasets` | Hugging Face library for dataset handling |
| `tiktoken` | Fast BPE tokenizer (used by GPT models) |
| `transformers` | Hugging Face transformers library |
| `numpy` | Numerical computing library |
| `pyyaml` | YAML configuration file parsing |
| `tqdm` | Progress bars for training loops |

---

## Step 1.3: Verify MLX Installation

Run this Python code to verify MLX is installed correctly:

```python
import mlx.core as mx

# Check MLX version
print(f"MLX version: {mx.__version__}")

# Check default device (should be 'gpu' on Apple Silicon)
print(f"Default device: {mx.default_device()}")
```

**Expected output**:
```
MLX version: 0.x.x
Default device: Device(gpu, 0)
```

If you see `Device(gpu, 0)`, MLX has detected your Apple Silicon GPU.

---

## Step 1.4: Test GPU Access

Run this code to confirm MLX can perform computations on your GPU:

```python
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
```

**Expected output**:
```
Input a: array([1, 2, 3, 4, 5], dtype=float32)
Input b: array([5, 4, 3, 2, 1], dtype=float32)
Result c = a * b + sin(a): array([5.84147, 8.9093, 9.14112, 7.24319, 4.04107], dtype=float32)

GPU computation successful!
```

---

## Step 1.5: Run Complete Verification Script

Create and run this test script to confirm everything is working:

```python
#!/usr/bin/env python3
"""
Environment verification script for LLM RL Training.
Run this to confirm your setup is correct.
"""

import sys

def check_python_version():
    """Check Python version is 3.10+"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"[FAIL] Python 3.10+ required, found {version.major}.{version.minor}")
        return False
    print(f"[OK] Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def check_packages():
    """Check all required packages are installed"""
    packages = {
        'mlx': 'mlx.core',
        'mlx-lm': 'mlx_lm',
        'datasets': 'datasets',
        'tiktoken': 'tiktoken',
        'transformers': 'transformers',
        'numpy': 'numpy',
        'pyyaml': 'yaml',
        'tqdm': 'tqdm'
    }

    all_ok = True
    for name, import_name in packages.items():
        try:
            __import__(import_name)
            print(f"[OK] {name} installed")
        except ImportError:
            print(f"[FAIL] {name} not installed")
            all_ok = False

    return all_ok

def check_mlx_gpu():
    """Check MLX can access GPU"""
    try:
        import mlx.core as mx

        device = mx.default_device()
        if 'gpu' not in str(device).lower():
            print(f"[WARN] MLX device is {device}, expected GPU")
            return False

        print(f"[OK] MLX default device: {device}")
        return True
    except Exception as e:
        print(f"[FAIL] MLX GPU check failed: {e}")
        return False

def check_gpu_computation():
    """Test actual GPU computation"""
    try:
        import mlx.core as mx

        # Create tensors
        a = mx.random.normal((100, 100))
        b = mx.random.normal((100, 100))

        # Matrix multiplication (good GPU test)
        c = mx.matmul(a, b)
        mx.synchronize()

        # Verify result shape
        assert c.shape == (100, 100), f"Unexpected shape: {c.shape}"

        print(f"[OK] GPU matrix multiplication successful (100x100 @ 100x100)")
        return True
    except Exception as e:
        print(f"[FAIL] GPU computation failed: {e}")
        return False

def main():
    print("=" * 60)
    print("LLM RL Training - Environment Verification")
    print("=" * 60)
    print()

    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_packages),
        ("MLX GPU Access", check_mlx_gpu),
        ("GPU Computation", check_gpu_computation),
    ]

    results = []
    for name, check_fn in checks:
        print(f"\n--- {name} ---")
        results.append(check_fn())

    print("\n" + "=" * 60)
    if all(results):
        print("ALL CHECKS PASSED - Your environment is ready!")
        print("=" * 60)
        return 0
    else:
        print("SOME CHECKS FAILED - Please fix the issues above")
        print("=" * 60)
        return 1

if __name__ == "__main__":
    sys.exit(main())
```

Save this as `verify_setup.py` and run:

```bash
python verify_setup.py
```

**Expected output**:
```
============================================================
LLM RL Training - Environment Verification
============================================================

--- Python Version ---
[OK] Python version: 3.11.x

--- Required Packages ---
[OK] mlx installed
[OK] mlx-lm installed
[OK] datasets installed
[OK] tiktoken installed
[OK] transformers installed
[OK] numpy installed
[OK] pyyaml installed
[OK] tqdm installed

--- MLX GPU Access ---
[OK] MLX default device: Device(gpu, 0)

--- GPU Computation ---
[OK] GPU matrix multiplication successful (100x100 @ 100x100)

============================================================
ALL CHECKS PASSED - Your environment is ready!
============================================================
```

---

## Troubleshooting

### "No module named 'mlx'"

Make sure you have Apple Silicon and are using the correct Python:

```bash
# Check your chip
uname -m  # Should output 'arm64'

# Ensure pip matches your Python
python3 -m pip install mlx
```

### MLX shows CPU instead of GPU

This typically happens on Intel Macs. MLX requires Apple Silicon (M1/M2/M3/M4). If you're on Intel, you'll need to use a different framework like PyTorch.

### Package installation fails

Try upgrading pip first:

```bash
pip install --upgrade pip
pip install mlx mlx-lm datasets tiktoken transformers numpy pyyaml tqdm
```

---

## Checkpoint

Before proceeding, verify you can answer these questions:

1. **What is your MLX version?** (Run `python -c "import mlx.core as mx; print(mx.__version__)"`)

2. **What device is MLX using?** (Should be `Device(gpu, 0)`)

3. **Did all verification checks pass?** (Run the verification script)

4. **Is your virtual environment activated?** (Should see `(venv)` in prompt)

If you answered yes to all of the above, your environment is ready!

---

## Next Steps

Your environment is now configured for LLM training. Continue to:

**[02_UNDERSTANDING_THE_MODEL.md](02_UNDERSTANDING_THE_MODEL.md)** - Understanding the Model Architecture

In the next section, you'll learn about the transformer architecture and the specific model we'll be training.

---

*Need help? Check the troubleshooting section above or refer to the [MLX documentation](https://ml-explore.github.io/mlx/).*
