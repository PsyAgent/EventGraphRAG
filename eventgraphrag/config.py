"""Configuration settings for EventGraphRAG."""

import os
from pathlib import Path

# API Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "xxx")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://www.dmxapi.cn/v1")

# Model Configuration
DEFAULT_LLM_MODEL = "qwen2.5-7b-instruct"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

# Processing Configuration
MAX_WORKERS = 100
MAX_TOKENS_PER_CHUNK = 512
MAX_TOKENS_PER_EMBEDDING_BATCH = 8000

# Similarity Configuration
SIMILARITY_THRESHOLD = 0.8
SIMILARITY_BLOCK_SIZE = 1000

# Activation Configuration
DEFAULT_ACTIVATION_THRESHOLD = 1.5

# Retrieval Configuration
TOP_K_CHUNKS = 10
TOP_N_EVENTS = 3

# Evaluation Configuration
EVALUATION_MAX_WORKERS = 100
