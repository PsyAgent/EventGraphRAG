"""EventGraphRAG: Event-based Graph Retrieval Augmented Generation."""

__version__ = "0.1.0"

from .models.event_index import EventAsIndex
from .retrieval.retriever import get_target_chunk
from .evaluation.evaluator import rate

__all__ = ["EventAsIndex", "get_target_chunk", "rate"]
