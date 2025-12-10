"""LLM and embedding utility functions."""

import math
from typing import List
import numpy as np
from openai import OpenAI


def get_client():
    """Get OpenAI client from config."""
    from ..config import OPENAI_API_KEY, OPENAI_BASE_URL

    return OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )


def llm(sys: str, context: str, model: str = "qwen2.5-7b-instruct") -> str:
    """Call LLM with system and user messages.

    Args:
        sys: System message
        context: User message
        model: Model name to use

    Returns:
        Model response content
    """
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": str(sys)},
            {"role": "user", "content": str(context)},
        ]
    ).choices[0].message.content
    return response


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


def embedding(context) -> List[List[float]]:
    """Generate text embeddings, supports batch processing with large inputs.

    Args:
        context: Text string or list of strings

    Returns:
        List of embedding vectors
    """
    client = get_client()

    # Handle empty input
    if not context:
        print("Received empty input, returning empty list.")
        return []

    # Ensure input is a list
    if not isinstance(context, list):
        print(f"Input is not a list, auto-converted, length: {len(context)}")
        context = [context]

    # Track valid texts and indices
    valid_texts = []
    valid_indices = []
    original_length = len(context)

    for idx, item in enumerate(context):
        text = str(item).strip() if item is not None else ""
        if text:
            valid_texts.append(text)
            valid_indices.append(idx)

    # Initialize result with zero vectors
    embedding_dim = 1536  # text-embedding-3-small default dimension
    result = [[0.0 for _ in range(embedding_dim)] for _ in range(original_length)]

    if not valid_texts:
        return result

    # Calculate total tokens and split into batches if needed
    total_tokens = count_tokens(valid_texts)
    all_embeddings = []

    if total_tokens <= 8000:
        # Direct processing
        response = client.embeddings.create(
            input=valid_texts,
            model="text-embedding-3-small"
        )
        all_embeddings = [item.embedding for item in response.data]
    else:
        # Batch processing
        batches = split_texts(valid_texts)
        print(f"\nText length exceeds single request limit, processing in batches.")
        print(f"Split into {len(batches)} batches.")
        for i, batch in enumerate(batches):
            print(f"\nProcessing batch {i+1}/{len(batches)}")
            response = client.embeddings.create(
                input=batch,
                model="text-embedding-3-small"
            )
            all_embeddings.extend([item.embedding for item in response.data])

    # Place valid embeddings back to correct positions
    for idx, emb in zip(valid_indices, all_embeddings):
        result[idx] = emb

    return result
