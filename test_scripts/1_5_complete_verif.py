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