# Guiding Tutorial: Reward Design

## What You'll Learn

This guide covers the reward functions that drive GRPO training. You will understand:

- How `extract_answer()` uses regex to find answers in model responses
- How `normalize_number()` handles currency, percentages, fractions, and other formats
- Why `accuracy_reward()` uses binary signals (1.0 or 0.0) instead of partial credit
- How `count_verification_patterns()` detects emergent self-checking behaviors
- How `format_reward()` ensures the model maintains proper `<think>` and `<answer>` tags
- Why format rewards prevent shortcuts during RL training
- How accuracy and format rewards combine in GRPO

## Prerequisites

Complete these guides before continuing:
- [01_SETUP.md](01_SETUP.md) - Environment Setup
- [02_UNDERSTANDING_MODEL.md](02_UNDERSTANDING_MODEL.md) - Model Architecture
- [03_DATA_PREPARATION.md](03_DATA_PREPARATION.md) - Data Pipeline
- [04_PRETRAINING.md](04_PRETRAINING.md) - Pretraining
- [05_SFT.md](05_SFT.md) - Supervised Fine-Tuning
- [06_GRPO_RL.md](06_GRPO_RL.md) - GRPO Training

## Estimated Time

~30 minutes reading

---

## 1. Reward Design Principles

The reward function is the most critical design decision in RL. It defines what "good" means for your model.

**Key principles from DeepSeek-R1:**

1. **Use rule-based rewards when possible** - Avoids reward hacking that occurs with learned reward models
2. **Binary accuracy signals work better** - No partial credit gaming
3. **Auxiliary rewards (format) should be small** - Accuracy dominates, format prevents degeneration
4. **Track emergent behaviors** - Monitor for self-verification patterns that emerge during training

For the theoretical foundation, see [TUTORIAL.md Chapter 7: Reward Design](../TUTORIAL.md#chapter-7-reward-design).

---

## 2. Math Reward Walkthrough

**File**: `src/rewards/math_reward.py`

### 2.1 extract_answer()

This function extracts the final answer from a model's response.

```python
def extract_answer(response: str) -> Optional[str]:
    """
    Extract the answer from <answer> tags.
    """
    # Primary: find <answer>...</answer> tags
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback patterns for responses without proper tags
    patterns = [
        r'[Tt]he\s+(?:final\s+)?answer\s+is\s+[:\s]*([^\n.]+)',  # "The answer is X"
        r'=\s*([^\n]+)$',                                        # "= X" at end
        r'(?:^|\n)([+-]?\d+(?:\.\d+)?(?:/\d+)?)\s*$',            # Standalone number
    ]
```

**How it works:**

1. **Primary extraction**: Looks for `<answer>...</answer>` tags using regex with `re.DOTALL` flag (matches across newlines)
2. **Fallback patterns**: If no tags found, tries common answer formats:
   - "The answer is 42" or "The final answer is 42"
   - "= 42" at the end of the response
   - A standalone number on its own line

**Why fallbacks matter**: During early RL training, the model may not always produce perfect tags. Fallbacks ensure we can still extract and reward correct answers.

### 2.2 normalize_number()

This function converts various number formats to a standard float for comparison.

```python
def normalize_number(s: str) -> Optional[float]:
    """
    Normalize a number string to float.
    Handles integers, decimals, fractions, percentages, and currency.
    """
    s = s.strip()

    # Remove common prefixes/suffixes
    s = re.sub(r'^[\$\£\€]', '', s)  # Currency: $50 -> 50
    s = re.sub(r'%$', '', s)          # Percentage: 50% -> 50
    s = re.sub(r',', '', s)           # Thousands: 1,000 -> 1000
```

**Handled formats:**

| Input | Output |
|-------|--------|
| `"42"` | `42.0` |
| `"3.14159"` | `3.14159` |
| `"$50.00"` | `50.0` |
| `"1,000"` | `1000.0` |
| `"50%"` | `50.0` |
| `"1/2"` | `0.5` |
| `"2 1/2"` | `2.5` (mixed number) |

**Edge case handling:**

```python
# Try fraction
if '/' in s:
    return float(Fraction(s))

# Try mixed number (e.g., "2 1/2")
parts = s.split()
if len(parts) == 2 and '/' in parts[1]:
    whole = float(parts[0])
    frac = float(Fraction(parts[1]))
    return whole + frac if whole >= 0 else whole - frac
```

### 2.3 accuracy_reward()

The core reward function that determines if an answer is correct.

```python
def accuracy_reward(
    response: str,
    ground_truth: str,
    partial_credit: bool = False,
) -> float:
    """
    Compute accuracy reward for a response.

    Returns:
        Reward value (1.0 for correct, 0.0 for incorrect)
    """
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

    # Numeric comparison with tolerance
    if numbers_equal(pred_value, true_value):
        return 1.0

    return 0.0
```

**Why binary rewards (no partial credit)?**

DeepSeek-R1 found that partial credit hurts more than helps:

1. **Clear signal**: The model knows exactly when it succeeded
2. **No gaming**: Cannot get points for "almost right" answers
3. **Forces precision**: The model must learn to be exact
4. **Simpler optimization**: Clearer gradient signal for RL

**Numeric tolerance:**

```python
def numbers_equal(a: float, b: float, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    return abs(a - b) <= atol + rtol * abs(b)
```

This handles floating-point precision issues (e.g., `0.1 + 0.2 = 0.30000000000000004`).

### 2.4 count_verification_patterns()

This function detects emergent self-checking behaviors.

```python
def count_verification_patterns(response: str) -> dict:
    """
    Count self-verification patterns in response.
    Used to detect emergent behaviors during RL.
    """
    patterns = {
        "verification": [
            r'\b[Ll]et\s+me\s+(check|verify|confirm)',
            r'\b[Cc]heck(ing)?:?\s',
            r'\b[Vv]erif(y|ying|ication)',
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
```

**Pattern categories:**

| Category | Example Phrases | What It Indicates |
|----------|----------------|-------------------|
| **verification** | "Let me check", "Verifying..." | Active answer checking |
| **reflection** | "Wait", "Actually", "Hmm" | Reconsidering approach |
| **self_correction** | "No, that's wrong", "Mistake" | Catching and fixing errors |

**Why track these?**

These patterns are **not explicitly trained** - they emerge during RL because they lead to higher accuracy rewards. Tracking them lets you:

1. Detect the "aha moment" when self-verification suddenly appears
2. Monitor training health (patterns should increase over time)
3. Compare different training configurations

---

## 3. Format Reward Walkthrough

**File**: `src/rewards/format_reward.py`

### 3.1 format_reward()

Checks for proper use of reasoning tags.

```python
def format_reward(
    response: str,
    require_think: bool = True,
    require_answer: bool = True,
) -> float:
    """
    Compute format reward based on proper tag usage.

    Returns:
        Reward value (0.0 to 1.0)
    """
    score = 0.0
    max_score = 0.0

    if require_think:
        max_score += 1.0
        has_think_open = "<think>" in response
        has_think_close = "</think>" in response

        if has_think_open and has_think_close:
            think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
            if think_match and len(think_match.group(1).strip()) > 0:
                score += 1.0  # Full credit: tags present with content
            else:
                score += 0.5  # Partial: tags but empty
        elif has_think_open or has_think_close:
            score += 0.25  # Partial: only one tag

    # Similar logic for <answer> tags...

    return score / max_score if max_score > 0 else 1.0
```

**Scoring breakdown:**

| Condition | Score |
|-----------|-------|
| Both tags present with content | 1.0 |
| Both tags present but empty | 0.5 |
| Only opening or closing tag | 0.25 |
| No tags at all | 0.0 |

### 3.2 detailed_format_check()

Returns a comprehensive dictionary of format checks.

```python
def detailed_format_check(response: str) -> Dict[str, bool]:
    """
    Perform detailed format checking.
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

    # Order check (think should come before answer)
    if checks["has_think_tags"] and checks["has_answer_tags"]:
        think_pos = response.find("</think>")
        answer_pos = response.find("<answer>")
        checks["correct_order"] = think_pos < answer_pos

    # No duplicate tags
    checks["single_think"] = response.count("<think>") == 1
    checks["single_answer"] = response.count("<answer>") == 1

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
```

**Use cases:**
- Debugging format issues during training
- Analyzing why certain responses received low format scores
- Building more sophisticated format rewards

### 3.3 reasoning_quality_reward()

Rewards indicators of structured reasoning.

```python
def reasoning_quality_reward(response: str) -> float:
    """
    Reward based on reasoning quality indicators.
    """
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if not think_match:
        return 0.0

    thinking = think_match.group(1)
    score = 0.0

    # Multiple sentences/steps
    sentences = re.split(r'[.!?\n]+', thinking)
    if len(sentences) >= 2:
        score += 0.3
    if len(sentences) >= 4:
        score += 0.2

    # Mathematical operations or logical connectors
    math_patterns = [r'\d+\s*[\+\-\*\/\=]\s*\d+', r'therefore', r'because']
    for pattern in math_patterns:
        if re.search(pattern, thinking, re.IGNORECASE):
            score += 0.1
            break

    # Step-by-step structure
    step_patterns = [r'step\s*\d', r'first', r'then', r'next', r'finally']
    for pattern in step_patterns:
        if re.search(pattern, thinking, re.IGNORECASE):
            score += 0.2
            break

    return min(1.0, score)
```

**Quality indicators:**

| Indicator | Score Contribution |
|-----------|-------------------|
| 2+ reasoning steps | +0.3 |
| 4+ reasoning steps | +0.2 (additional) |
| Math operations | +0.1 |
| Step markers ("first", "then") | +0.2 |

---

## 4. Why Format Rewards Matter

Without format rewards, the model may take shortcuts during RL:

**Problem scenario:**
1. Model discovers it can output just `<answer>42</answer>` without thinking
2. This is faster (fewer tokens to generate)
3. If it happens to be correct, it gets full accuracy reward
4. Model learns to skip reasoning entirely

**Solution:**
- Format reward ensures the `<think>` tags stay present
- Reasoning remains visible and can be reinforced
- Emergent verification behaviors have space to develop

**The balance:**
- Too high format weight: Model focuses on format over correctness
- Too low format weight: Format degrades, reasoning disappears
- Sweet spot (DeepSeek): `accuracy_weight=1.0`, `format_weight=0.1`

---

## 5. How Rewards Combine in GRPO

In `src/training/grpo.py`, rewards are combined:

```python
def compute_rewards(self, responses, ground_truths):
    accuracy_rewards = np.array([
        accuracy_reward(r, gt) for r, gt in zip(responses, ground_truths)
    ])

    format_rewards = np.array([format_reward(r) for r in responses])

    # Total reward
    total = (
        self.config.accuracy_weight * accuracy_rewards +   # 1.0 * accuracy
        self.config.format_weight * format_rewards         # 0.1 * format
    )

    return total, {
        "accuracy": accuracy_rewards,
        "format": format_rewards,
    }
```

**Default weights:**
- `accuracy_weight = 1.0` - Full weight on correctness
- `format_weight = 0.1` - Small nudge for proper formatting

**Reward range:**
- Minimum: 0.0 (wrong answer, no format)
- Maximum: 1.1 (correct answer + perfect format)

**Group-relative normalization:**

After computing raw rewards, GRPO normalizes within each group of samples per question:

```python
def compute_advantages(self, rewards, G):
    rewards = rewards.reshape(num_questions, G)
    mean = rewards.mean(axis=1, keepdims=True)
    std = rewards.std(axis=1, keepdims=True)
    advantages = (rewards - mean) / (std + 1e-8)
    return advantages.flatten()
```

This means:
- Within each group, some responses are "above average" (+advantage)
- Others are "below average" (-advantage)
- The model learns to produce more of the better responses

---

## 6. Checkpoint Questions

Before continuing, verify your understanding:

1. **Answer Extraction**: What happens if a model response contains `<answer>42</answer>` and also ends with "= 50"? Which value does `extract_answer()` return?

2. **Number Normalization**: What float value does `normalize_number("2 1/4")` return?

3. **Binary Rewards**: Why does DeepSeek-R1 recommend against partial credit for math problems?

4. **Format Scoring**: If a response has `<think>reasoning here</think>` but is missing `<answer>` tags entirely, what format reward does it receive?

5. **Emergent Behaviors**: Which category of verification patterns would the phrase "Wait, let me reconsider" match?

6. **Reward Combination**: With default weights, what total reward does a response receive if it has the correct answer (accuracy=1.0) but only partial format compliance (format=0.5)?

<details>
<summary>Answers</summary>

1. **42** - The `<answer>` tag match is checked first and returned immediately if found.

2. **2.25** - The mixed number handler parses "2" as whole and "1/4" as fraction (0.25).

3. Partial credit allows gaming (getting points for "almost right"), provides unclear gradient signals, and doesn't force the precision needed for math problems.

4. **0.5** - Full credit (1.0) for think tags with content, 0.0 for missing answer tags, averaged = 0.5.

5. **reflection** - "Wait" and "reconsider" match reflection patterns.

6. **1.05** - (1.0 * 1.0) + (0.1 * 0.5) = 1.0 + 0.05 = 1.05

</details>

---

## Next Steps

Continue to [08_ASSESSMENT.md](08_ASSESSMENT.md) to learn how to evaluate your trained models and interpret the results.

---

*This guide covers the reward functions in `src/rewards/`. For the theoretical foundation of reward design in RL, see [TUTORIAL.md Chapter 7](../TUTORIAL.md#chapter-7-reward-design).*
