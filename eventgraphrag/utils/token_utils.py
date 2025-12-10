"""Token counting utility functions."""

import math
from typing import List


def count_tokens(texts: List[str]) -> int:
    """Calculate total tokens for text list (simplified estimation).

    Args:
        texts: List of text strings

    Returns:
        Estimated total token count
    """
    total = 0
    for text in texts:
        # Simplified estimation: ~0.74 tokens per character
        total += math.ceil(len(text) * 0.74)
    return total


def split_texts(texts: List[str], max_tokens: int = 8000) -> List[List[str]]:
    """Split text list into batches not exceeding max_tokens.

    Args:
        texts: List of text strings
        max_tokens: Maximum tokens per batch

    Returns:
        List of text batches
    """
    if not texts:
        return [[]]

    batches = []
    current_batch = []
    current_tokens = 0

    for text in texts:
        text_tokens = math.ceil(len(text) * 0.74)

        if current_tokens + text_tokens > max_tokens:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

        current_batch.append(text)
        current_tokens += text_tokens

    if current_batch:
        batches.append(current_batch)

    return batches
