"""
Math accuracy reward function for RL training.
Verifies correctness of generated answers against ground truth.
"""

import re
from typing import Optional, Tuple, Union
from fractions import Fraction


def extract_answer(response: str) -> Optional[str]:
    """
    Extract the answer from <answer> tags.

    Args:
        response: Model response text

    Returns:
        Extracted answer string, or None if not found
    """
    # Try to find <answer>...</answer> tags
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: look for "The answer is X" or "= X" at the end
    patterns = [
        r'[Tt]he\s+(?:final\s+)?answer\s+is\s+[:\s]*([^\n.]+)',
        r'=\s*([^\n]+)$',
        r'(?:^|\n)([+-]?\d+(?:\.\d+)?(?:/\d+)?)\s*$',
    ]

    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            return match.group(1).strip()

    return None


def normalize_number(s: str) -> Optional[float]:
    """
    Normalize a number string to float.
    Handles integers, decimals, fractions, percentages, and currency.

    Args:
        s: Number string

    Returns:
        Normalized float value, or None if parsing fails
    """
    if s is None:
        return None

    # Clean the string
    s = s.strip()

    # Remove common prefixes/suffixes
    s = re.sub(r'^[\$\£\€]', '', s)  # Currency
    s = re.sub(r'%$', '', s)  # Percentage
    s = re.sub(r',', '', s)  # Thousands separator
    s = s.strip()

    if not s:
        return None

    try:
        # Try direct float conversion
        return float(s)
    except ValueError:
        pass

    # Try fraction
    try:
        if '/' in s:
            return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass

    # Try mixed number (e.g., "2 1/2")
    try:
        parts = s.split()
        if len(parts) == 2 and '/' in parts[1]:
            whole = float(parts[0])
            frac = float(Fraction(parts[1]))
            return whole + frac if whole >= 0 else whole - frac
    except (ValueError, ZeroDivisionError):
        pass

    return None


def numbers_equal(a: float, b: float, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    """
    Check if two numbers are approximately equal.

    Args:
        a, b: Numbers to compare
        rtol: Relative tolerance
        atol: Absolute tolerance

    Returns:
        True if numbers are approximately equal
    """
    return abs(a - b) <= atol + rtol * abs(b)


def accuracy_reward(
    response: str,
    ground_truth: str,
    partial_credit: bool = False,
) -> float:
    """
    Compute accuracy reward for a response.

    Args:
        response: Model response text
        ground_truth: Expected answer
        partial_credit: Whether to give partial credit

    Returns:
        Reward value (1.0 for correct, 0.0 for incorrect)
    """
    # Extract answer from response
    extracted = extract_answer(response)

    if extracted is None:
        return 0.0

    # Normalize both answers
    pred_value = normalize_number(extracted)
    true_value = normalize_number(ground_truth)

    if pred_value is None or true_value is None:
        # Fall back to string comparison
        pred_clean = re.sub(r'\s+', '', extracted.lower())
        true_clean = re.sub(r'\s+', '', ground_truth.lower())
        return 1.0 if pred_clean == true_clean else 0.0

    # Numeric comparison
    if numbers_equal(pred_value, true_value):
        return 1.0

    # Partial credit based on proximity (optional)
    if partial_credit:
        rel_error = abs(pred_value - true_value) / (abs(true_value) + 1e-10)
        if rel_error < 0.1:
            return 0.5  # Within 10%
        elif rel_error < 0.5:
            return 0.2  # Within 50%

    return 0.0


def batch_accuracy_reward(
    responses: list,
    ground_truths: list,
    partial_credit: bool = False,
) -> list:
    """
    Compute accuracy rewards for a batch of responses.

    Args:
        responses: List of model response texts
        ground_truths: List of expected answers
        partial_credit: Whether to give partial credit

    Returns:
        List of reward values
    """
    return [
        accuracy_reward(r, gt, partial_credit)
        for r, gt in zip(responses, ground_truths)
    ]


def extract_reasoning_steps(response: str) -> list:
    """
    Extract reasoning steps from response for analysis.

    Args:
        response: Model response text

    Returns:
        List of reasoning steps
    """
    # Try to extract from <think> tags
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)

    if think_match:
        thinking = think_match.group(1).strip()
    else:
        # Use the whole response except answer tags
        thinking = re.sub(r'<answer>.*?</answer>', '', response, flags=re.DOTALL).strip()

    # Split into steps (by newline or sentence)
    steps = re.split(r'\n+|(?<=[.!?])\s+', thinking)
    steps = [s.strip() for s in steps if s.strip()]

    return steps


def count_verification_patterns(response: str) -> dict:
    """
    Count self-verification patterns in response.
    Used to detect emergent behaviors during RL.

    Args:
        response: Model response text

    Returns:
        Dictionary of pattern counts
    """
    patterns = {
        "verification": [
            r'\b[Ll]et\s+me\s+(check|verify|confirm)',
            r'\b[Cc]heck(ing)?:?\s',
            r'\b[Vv]erif(y|ying|ication)',
            r'✓|✗|√',
        ],
        "reflection": [
            r'\b[Ww]ait\b',
            r'\b[Aa]ctually\b',
            r'\b[Oo]n\s+second\s+thought',
            r'\b[Ll]et\s+me\s+(re)?think',
            r'\b[Hh]mm\b',
        ],
        "self_correction": [
            r'\b[Nn]o,?\s+that\'?s?\s+(wrong|incorrect|not\s+right)',
            r'\b[Mm]istake\b',
            r'\b[Cc]orrect(ing|ion)\b',
            r'\b[Ss]hould\s+be\b',
        ],
    }

    counts = {}
    for category, pattern_list in patterns.items():
        count = 0
        for pattern in pattern_list:
            count += len(re.findall(pattern, response))
        counts[category] = count

    return counts


if __name__ == "__main__":
    # Test the reward function
    test_cases = [
        # Correct answers
        ("<think>2+2=4</think>\n<answer>4</answer>", "4", 1.0),
        ("<think>Working...</think>\n<answer>42</answer>", "42", 1.0),
        ("<think>Calculate</think>\n<answer>3.14159</answer>", "3.14159", 1.0),

        # Incorrect answers
        ("<think>2+2=5</think>\n<answer>5</answer>", "4", 0.0),
        ("<think>Working...</think>\n<answer>wrong</answer>", "42", 0.0),

        # Missing answer tags
        ("The answer is 42", "42", 1.0),  # Fallback extraction
        ("No answer here", "42", 0.0),

        # Numeric variations
        ("<answer>1,000</answer>", "1000", 1.0),
        ("<answer>$50.00</answer>", "50", 1.0),
        ("<answer>1/2</answer>", "0.5", 1.0),
    ]

    print("Testing accuracy_reward:")
    for response, truth, expected in test_cases:
        reward = accuracy_reward(response, truth)
        status = "✓" if reward == expected else "✗"
        print(f"  {status} reward={reward:.1f} (expected {expected:.1f})")
        if reward != expected:
            print(f"    Response: {response[:50]}...")
            print(f"    Truth: {truth}")

    # Test verification pattern detection
    print("\nTesting verification patterns:")
    response = """<think>
Let me solve this step by step.
23 + 45 = 68
Wait, let me verify this.
23 + 45... yes, that's 68. ✓
Actually, I should double-check.
68 - 23 = 45, correct!
</think>
<answer>68</answer>"""

    patterns = count_verification_patterns(response)
    print(f"  Verification: {patterns['verification']}")
    print(f"  Reflection: {patterns['reflection']}")
    print(f"  Self-correction: {patterns['self_correction']}")
