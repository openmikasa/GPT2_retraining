"""
Format reward function for RL training.
Checks for proper use of <think> and <answer> tags.
"""

import re
from typing import Dict, Tuple


def format_reward(
    response: str,
    require_think: bool = True,
    require_answer: bool = True,
) -> float:
    """
    Compute format reward based on proper tag usage.

    Args:
        response: Model response text
        require_think: Whether to require <think> tags
        require_answer: Whether to require <answer> tags

    Returns:
        Reward value (0.0 to 1.0)
    """
    score = 0.0
    max_score = 0.0

    # Check for <think> tags
    if require_think:
        max_score += 1.0
        has_think_open = "<think>" in response
        has_think_close = "</think>" in response

        if has_think_open and has_think_close:
            # Check proper nesting
            think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
            if think_match and len(think_match.group(1).strip()) > 0:
                score += 1.0
            else:
                score += 0.5  # Has tags but empty or malformed
        elif has_think_open or has_think_close:
            score += 0.25  # Has only one tag

    # Check for <answer> tags
    if require_answer:
        max_score += 1.0
        has_answer_open = "<answer>" in response
        has_answer_close = "</answer>" in response

        if has_answer_open and has_answer_close:
            # Check proper nesting and non-empty
            answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
            if answer_match and len(answer_match.group(1).strip()) > 0:
                score += 1.0
            else:
                score += 0.5  # Has tags but empty
        elif has_answer_open or has_answer_close:
            score += 0.25  # Has only one tag

    return score / max_score if max_score > 0 else 1.0


def detailed_format_check(response: str) -> Dict[str, bool]:
    """
    Perform detailed format checking.

    Args:
        response: Model response text

    Returns:
        Dictionary of format checks
    """
    checks = {}

    # Basic tag presence
    checks["has_think_open"] = "<think>" in response
    checks["has_think_close"] = "</think>" in response
    checks["has_answer_open"] = "<answer>" in response
    checks["has_answer_close"] = "</answer>" in response

    # Complete tags
    checks["has_think_tags"] = checks["has_think_open"] and checks["has_think_close"]
    checks["has_answer_tags"] = checks["has_answer_open"] and checks["has_answer_close"]

    # Content in tags
    if checks["has_think_tags"]:
        match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
        checks["think_has_content"] = match is not None and len(match.group(1).strip()) > 0
    else:
        checks["think_has_content"] = False

    if checks["has_answer_tags"]:
        match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
        checks["answer_has_content"] = match is not None and len(match.group(1).strip()) > 0
    else:
        checks["answer_has_content"] = False

    # Order check (think should come before answer)
    if checks["has_think_tags"] and checks["has_answer_tags"]:
        think_pos = response.find("</think>")
        answer_pos = response.find("<answer>")
        checks["correct_order"] = think_pos < answer_pos
    else:
        checks["correct_order"] = True  # Not applicable

    # No extra tags
    checks["single_think"] = response.count("<think>") == 1 and response.count("</think>") == 1
    checks["single_answer"] = response.count("<answer>") == 1 and response.count("</answer>") == 1

    # Overall validity
    checks["valid_format"] = (
        checks["has_think_tags"] and
        checks["has_answer_tags"] and
        checks["think_has_content"] and
        checks["answer_has_content"] and
        checks["correct_order"] and
        checks["single_think"] and
        checks["single_answer"]
    )

    return checks


def length_reward(
    response: str,
    min_length: int = 50,
    max_length: int = 1000,
    target_length: int = 200,
) -> float:
    """
    Reward based on response length.
    Encourages appropriate length reasoning.

    Args:
        response: Model response text
        min_length: Minimum acceptable length
        max_length: Maximum acceptable length
        target_length: Ideal response length

    Returns:
        Reward value (0.0 to 1.0)
    """
    length = len(response)

    if length < min_length:
        # Penalty for too short
        return length / min_length * 0.5
    elif length > max_length:
        # Penalty for too long
        excess = length - max_length
        penalty = min(0.5, excess / max_length)
        return 1.0 - penalty
    else:
        # Within acceptable range
        # Slight bonus for being closer to target
        distance = abs(length - target_length)
        bonus = max(0, 1.0 - distance / target_length) * 0.1
        return 0.9 + bonus


def reasoning_quality_reward(response: str) -> float:
    """
    Reward based on reasoning quality indicators.

    Args:
        response: Model response text

    Returns:
        Reward value (0.0 to 1.0)
    """
    # Extract thinking content
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if not think_match:
        return 0.0

    thinking = think_match.group(1)

    score = 0.0

    # Check for structured reasoning
    # 1. Has multiple sentences/steps
    sentences = re.split(r'[.!?\n]+', thinking)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) >= 2:
        score += 0.3
    if len(sentences) >= 4:
        score += 0.2

    # 2. Contains mathematical operations or logical connectors
    math_patterns = [r'\d+\s*[\+\-\*\/\=]\s*\d+', r'therefore', r'because', r'so\s', r'thus']
    for pattern in math_patterns:
        if re.search(pattern, thinking, re.IGNORECASE):
            score += 0.1
            break

    # 3. Shows step-by-step structure
    step_patterns = [r'step\s*\d', r'first', r'then', r'next', r'finally', r'\d+[\.\)]\s']
    for pattern in step_patterns:
        if re.search(pattern, thinking, re.IGNORECASE):
            score += 0.2
            break

    # 4. Not just repeating the question
    # (simple heuristic: thinking should be longer than typical question)
    if len(thinking) > 50:
        score += 0.2

    return min(1.0, score)


def combined_format_reward(
    response: str,
    weights: Dict[str, float] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute combined format reward with component breakdown.

    Args:
        response: Model response text
        weights: Optional weights for components

    Returns:
        Tuple of (total_reward, component_rewards)
    """
    if weights is None:
        weights = {
            "format": 0.5,
            "length": 0.2,
            "quality": 0.3,
        }

    components = {
        "format": format_reward(response),
        "length": length_reward(response),
        "quality": reasoning_quality_reward(response),
    }

    total = sum(weights[k] * components[k] for k in weights)

    return total, components


def batch_format_reward(responses: list) -> list:
    """
    Compute format rewards for a batch of responses.

    Args:
        responses: List of model response texts

    Returns:
        List of reward values
    """
    return [format_reward(r) for r in responses]


if __name__ == "__main__":
    # Test the format reward
    test_cases = [
        # Perfect format
        ("<think>\nLet me solve this.\n2 + 2 = 4\n</think>\n<answer>4</answer>", 1.0),
        # Missing think
        ("<answer>4</answer>", 0.5),
        # Missing answer
        ("<think>Working...</think>", 0.5),
        # Empty tags
        ("<think></think><answer></answer>", 0.5),
        # No tags
        ("The answer is 4", 0.0),
        # Partial tags
        ("<think>Working...", 0.25),
    ]

    print("Testing format_reward:")
    for response, expected in test_cases:
        reward = format_reward(response)
        status = "✓" if abs(reward - expected) < 0.01 else "✗"
        print(f"  {status} reward={reward:.2f} (expected {expected:.2f}): {response[:40]}...")

    # Test detailed check
    print("\nTesting detailed_format_check:")
    good_response = "<think>\nStep 1: Add the numbers.\n23 + 45 = 68\n</think>\n<answer>68</answer>"
    checks = detailed_format_check(good_response)
    print(f"  Good response checks:")
    for key, value in checks.items():
        print(f"    {key}: {value}")

    # Test combined reward
    print("\nTesting combined_format_reward:")
    total, components = combined_format_reward(good_response)
    print(f"  Total: {total:.3f}")
    for key, value in components.items():
        print(f"    {key}: {value:.3f}")
