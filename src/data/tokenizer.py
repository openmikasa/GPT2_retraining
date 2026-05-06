"""
Tokenizer wrapper for GPT-2 tokenizer.
Adds special tokens for chain-of-thought reasoning.
"""

from typing import List, Optional, Union
import tiktoken


class Tokenizer:
    """
    Wrapper around tiktoken GPT-2 tokenizer with special tokens.
    """

    # Special tokens for chain-of-thought
    SPECIAL_TOKENS = {
        "<|user|>": 50258,
        "<|assistant|>": 50259,
        "<think>": 50260,
        "</think>": 50261,
        "<answer>": 50262,
        "</answer>": 50263,
        "<|endoftext|>": 50256,
    }

    def __init__(self, add_special_tokens: bool = True):
        """
        Initialize tokenizer.

        Args:
            add_special_tokens: Whether to add special tokens for CoT
        """
        # Load base GPT-2 tokenizer
        self.base_tokenizer = tiktoken.get_encoding("gpt2")
        self.add_special_tokens = add_special_tokens

        # Vocab size
        self._vocab_size = 50257  # Base GPT-2
        if add_special_tokens:
            self._vocab_size = 50264  # + 7 special tokens

        # Create reverse mapping for special tokens
        self.special_token_ids = self.SPECIAL_TOKENS if add_special_tokens else {}
        self.id_to_special_token = {v: k for k, v in self.special_token_ids.items()}

        # Common tokens
        self.pad_token_id = self.SPECIAL_TOKENS["<|endoftext|>"]
        self.eos_token_id = self.SPECIAL_TOKENS["<|endoftext|>"]
        self.bos_token_id = self.SPECIAL_TOKENS["<|endoftext|>"]

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self._vocab_size

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        max_length: Optional[int] = None,
        truncation: bool = True,
        padding: bool = False,
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Text to encode
            add_special_tokens: Whether to add BOS/EOS tokens
            max_length: Maximum sequence length
            truncation: Whether to truncate to max_length
            padding: Whether to pad to max_length

        Returns:
            List of token IDs
        """
        # Handle special tokens by replacing them before encoding
        tokens = []

        if self.add_special_tokens and any(st in text for st in self.special_token_ids):
            # Split text by special tokens and encode parts
            remaining = text
            while remaining:
                # Find earliest special token
                earliest_pos = len(remaining)
                earliest_token = None

                for special_token in self.special_token_ids:
                    pos = remaining.find(special_token)
                    if pos != -1 and pos < earliest_pos:
                        earliest_pos = pos
                        earliest_token = special_token

                if earliest_token is None:
                    # No more special tokens, encode remaining
                    if remaining:
                        tokens.extend(self.base_tokenizer.encode(remaining))
                    break
                else:
                    # Encode text before special token
                    if earliest_pos > 0:
                        tokens.extend(self.base_tokenizer.encode(remaining[:earliest_pos]))
                    # Add special token ID
                    tokens.append(self.special_token_ids[earliest_token])
                    # Move past special token
                    remaining = remaining[earliest_pos + len(earliest_token):]
        else:
            tokens = self.base_tokenizer.encode(text)

        # Add BOS/EOS if requested
        if add_special_tokens:
            tokens = [self.bos_token_id] + tokens + [self.eos_token_id]

        # Truncation
        if truncation and max_length is not None and len(tokens) > max_length:
            tokens = tokens[:max_length]

        # Padding
        if padding and max_length is not None and len(tokens) < max_length:
            tokens = tokens + [self.pad_token_id] * (max_length - len(tokens))

        return tokens

    def decode(
        self,
        token_ids: Union[List[int], "mx.array"],
        skip_special_tokens: bool = False,
    ) -> str:
        """
        Decode token IDs to text.

        Args:
            token_ids: Token IDs to decode
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text
        """
        # Convert to list if necessary
        if hasattr(token_ids, 'tolist'):
            token_ids = token_ids.tolist()

        # Handle special tokens
        result = []
        regular_tokens = []

        for token_id in token_ids:
            if token_id in self.id_to_special_token:
                # Decode accumulated regular tokens
                if regular_tokens:
                    result.append(self.base_tokenizer.decode(regular_tokens))
                    regular_tokens = []
                # Add special token (unless skipping)
                if not skip_special_tokens:
                    result.append(self.id_to_special_token[token_id])
            else:
                regular_tokens.append(token_id)

        # Decode remaining tokens
        if regular_tokens:
            result.append(self.base_tokenizer.decode(regular_tokens))

        return "".join(result)

    def batch_encode(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        truncation: bool = True,
        padding: bool = True,
    ) -> dict:
        """
        Batch encode multiple texts.

        Args:
            texts: List of texts to encode
            max_length: Maximum sequence length
            truncation: Whether to truncate
            padding: Whether to pad (to longest in batch if max_length is None)

        Returns:
            Dictionary with 'input_ids' and 'attention_mask'
        """
        encoded = [
            self.encode(text, max_length=max_length, truncation=truncation, padding=False)
            for text in texts
        ]

        # Find max length in batch
        if padding:
            batch_max_len = max_length or max(len(e) for e in encoded)

            # Pad sequences
            input_ids = []
            attention_mask = []

            for tokens in encoded:
                pad_len = batch_max_len - len(tokens)
                input_ids.append(tokens + [self.pad_token_id] * pad_len)
                attention_mask.append([1] * len(tokens) + [0] * pad_len)

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
        else:
            return {"input_ids": encoded}

    def batch_decode(
        self,
        token_ids_list: List[List[int]],
        skip_special_tokens: bool = False,
    ) -> List[str]:
        """Batch decode multiple sequences."""
        return [
            self.decode(token_ids, skip_special_tokens=skip_special_tokens)
            for token_ids in token_ids_list
        ]


def get_tokenizer(add_special_tokens: bool = True) -> Tokenizer:
    """Get tokenizer instance."""
    return Tokenizer(add_special_tokens=add_special_tokens)


if __name__ == "__main__":
    # Test tokenizer
    tokenizer = Tokenizer()

    # Test basic encoding/decoding
    text = "Hello, world!"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    print(f"Text: {text}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")

    # Test special tokens
    cot_text = "<|user|>\nWhat is 2+2?\n<|assistant|>\n<think>\nLet me add 2 and 2.\n</think>\n<answer>4</answer>"
    tokens = tokenizer.encode(cot_text)
    decoded = tokenizer.decode(tokens)
    print(f"\nCoT Text: {cot_text}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")

    # Test batch encoding
    texts = ["Hello", "World", "This is a longer sentence"]
    batch = tokenizer.batch_encode(texts, padding=True)
    print(f"\nBatch input_ids: {batch['input_ids']}")
    print(f"Batch attention_mask: {batch['attention_mask']}")
