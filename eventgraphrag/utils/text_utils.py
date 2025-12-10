"""Text processing utility functions."""

import json
import re
import tiktoken
from typing import List


def extract_json(text: str) -> dict:
    """Extract JSON object from text.

    Supports:
    1. Pure JSON format text
    2. JSON wrapped in ```json code blocks
    3. JSON object contained in text

    Args:
        text: Text containing JSON

    Returns:
        Parsed JSON object or None if not found
    """
    # Case 1: Check for ```json wrapped code block
    if "```json" in text.lower() and "```" in text:
        code_block_pattern = r'```json(.*?)```'
        match = re.search(code_block_pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

    # Case 2: Check for regular code block (wrapped in ```)
    if "```" in text:
        code_block_pattern = r'```(.*?)```'
        match = re.search(code_block_pattern, text, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

    # Case 3: Try to parse entire text directly
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Case 4: Extract JSON object from text
    json_pattern = r'(\{.*?\})'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    # No valid JSON found
    return None


def flatten_list(nested_list):
    """Flatten a nested list recursively.

    Args:
        nested_list: List that may contain nested lists

    Returns:
        Flattened list
    """
    result = []
    for item in nested_list:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result


def split_text_by_tokens_preserve_sentences(
    text: str,
    max_tokens: int = 512,
    model: str = "gpt-4o-mini"
) -> List[str]:
    """Split text into chunks not exceeding max_tokens while preserving sentence integrity.

    Args:
        text: Original text to split
        max_tokens: Maximum tokens per chunk
        model: Model name for tiktoken encoding

    Returns:
        List of text chunks
    """
    if not text:
        return []

    # Sentence splitting using regex (simplified logic)
    sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_endings.split(text)

    # If no sentence endings found, split by newlines
    if len(sentences) == 1:
        sentences = text.split('\n')

    # If still only one element, split by paragraphs (2+ newlines)
    if len(sentences) == 1:
        sentences = re.split(r'\n{2,}', text)

    encoding = tiktoken.encoding_for_model(model)

    chunks = []
    current_chunk_sentences = []
    current_chunk_token_count = 0

    for sentence in sentences:
        sentence_tokens = encoding.encode(sentence)
        sentence_token_count = len(sentence_tokens)

        # If single sentence exceeds max_tokens, add it as separate chunk
        if sentence_token_count > max_tokens:
            if current_chunk_sentences:
                chunks.append(" ".join(current_chunk_sentences))
                current_chunk_sentences = []
                current_chunk_token_count = 0

            chunks.append(sentence)
            continue

        # Check if adding this sentence would exceed token limit
        if current_chunk_token_count + sentence_token_count <= max_tokens:
            current_chunk_sentences.append(sentence)
            current_chunk_token_count += sentence_token_count
        else:
            # Save current chunk and start new one
            chunks.append(" ".join(current_chunk_sentences))
            current_chunk_sentences = [sentence]
            current_chunk_token_count = sentence_token_count

    # Add final chunk if not empty
    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))

    return chunks
