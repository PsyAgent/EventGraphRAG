"""Tests for text utility functions."""

import pytest
from eventgraphrag.utils.text_utils import extract_json, flatten_list


def test_extract_json_from_code_block():
    """Test extracting JSON from code block."""
    text = '''```json
{
  "entity": ["John", "Mary", "TechCorp"]
}
```'''
    result = extract_json(text)
    assert result is not None
    assert "entity" in result
    assert len(result["entity"]) == 3


def test_extract_json_from_plain_text():
    """Test extracting JSON from plain text."""
    text = '{"name": "test", "value": 42}'
    result = extract_json(text)
    assert result is not None
    assert result["name"] == "test"
    assert result["value"] == 42


def test_flatten_list():
    """Test flattening nested lists."""
    nested = [[1, 2], [3, [4, 5]], 6]
    result = flatten_list(nested)
    assert result == [1, 2, 3, 4, 5, 6]


def test_flatten_list_empty():
    """Test flattening empty list."""
    result = flatten_list([])
    assert result == []


def test_flatten_list_no_nesting():
    """Test flattening already flat list."""
    flat = [1, 2, 3, 4, 5]
    result = flatten_list(flat)
    assert result == [1, 2, 3, 4, 5]
