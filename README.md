# EventGraphRAG

English | [简体中文](README_zh.md)

Event-based Graph Retrieval Augmented Generation (EventGraphRAG) is a Python library for building event-centric knowledge graphs from documents and using them for enhanced retrieval-augmented generation.

## Features

- **Event Extraction**: Automatically extract events and entities from text documents
- **Graph Construction**: Build knowledge graphs with event nodes and relationships
- **Similarity-based Linking**: Connect similar entities across chunks using embeddings
- **Event Activation**: Compute chunk relevance using inverse document frequency
- **LLM-based Reasoning**: Use language models to infer event relationships
- **Efficient Retrieval**: Retrieve relevant chunks based on event graph traversal
- **Parallel Processing**: Concurrent processing for improved performance

## Installation

### Using uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/eventgraphrag.git
cd eventgraphrag

# Install dependencies with uv
uv sync

# Or install in development mode
uv pip install -e .
```

## Configuration

1. Copy the example config file:
```bash
cp config/config.example.env .env
```

2. Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
```

Or set environment variables:
```bash
export OPENAI_API_KEY=your_api_key_here
export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Quick Start

```python
from eventgraphrag import EventAsIndex
from eventgraphrag.utils.text_utils import split_text_by_tokens_preserve_sentences
from eventgraphrag.utils.llm_utils import embedding
import numpy as np

# 1. Load and chunk your text
text = "Your long document text here..."
chunks = split_text_by_tokens_preserve_sentences(text, max_tokens=512)

# 2. Build the event graph index
model = EventAsIndex(chunks)
model.process_all_chunks()
model.compute_similarity_edges(threshold=0.8)
model.activate_event(s=1.5)
model.update_event()
model.event_sentecne_process()

# 3. Prepare questions
questions = ["What happened in the story?", "Who was involved?"]
question_embeddings = np.array(embedding(questions))

# 4. Retrieve relevant chunks
from eventgraphrag.retrieval import get_target_chunk

for i, question in enumerate(questions):
    target_chunks = get_target_chunk(
        question_em=question_embeddings[i],
        event_sentencelist=model.event_sentencelist,
        event_sentencelist_em=model.event_sentencelist_em,
        event_sentencelistwithid=model.event_sentencelistwithid,
        G_eventsentence=model.G_eventsentence
    )

    # Get the actual chunk texts
    retrieved_texts = [chunks[idx] for idx in target_chunks]
    print(f"Question: {question}")
    print(f"Retrieved {len(retrieved_texts)} chunks")
```

## Advanced Usage

### Custom Configuration

```python
from eventgraphrag import EventAsIndex
from eventgraphrag import config

# Modify configuration
config.SIMILARITY_THRESHOLD = 0.85
config.MAX_WORKERS = 50
config.TOP_K_CHUNKS = 15

# Use custom configuration
model = EventAsIndex(chunks)
model.compute_similarity_edges(
    threshold=config.SIMILARITY_THRESHOLD,
    block_size=1000
)
```

### Evaluation

```python
from eventgraphrag.evaluation import RAGContext, justdoit, rate

# Prepare evaluation context
ctx = RAGContext(
    question_emb=question_embeddings,
    questions_raw=questions,
    answers=ground_truth_answers,
    model=model
)

# Get answers
llm_answers, recall_lists = justdoit(ctx)

# Evaluate
score = rate(llm_answers, ground_truth_answers, questions)
print(f"Average score: {score}")
```

## Project Structure

```
EventGraphRAG/
├── eventgraphrag/           # Main package
│   ├── __init__.py
│   ├── config.py           # Configuration settings
│   ├── models/             # Core models
│   │   ├── event_index.py  # EventAsIndex class
│   │   └── chunk_processor.py
│   ├── utils/              # Utility functions
│   │   ├── llm_utils.py    # LLM and embedding functions
│   │   ├── text_utils.py   # Text processing
│   │   ├── token_utils.py  # Token counting
│   │   └── prompts.py      # LLM prompts
│   ├── retrieval/          # Retrieval functions
│   │   └── retriever.py
│   └── evaluation/         # Evaluation tools
│       └── evaluator.py
├── examples/               # Example scripts
│   └── basic_usage.py
├── tests/                  # Unit tests
├── config/                 # Configuration files
│   └── config.example.env
├── requirements.txt        # Dependencies
├── setup.py               # Installation script
└── README.md              # This file
```

## How It Works

1. **Text Chunking**: Documents are split into chunks while preserving sentence boundaries
2. **Entity & Event Extraction**: LLM extracts entities and event sequences from each chunk
3. **Embedding**: All entities and events are embedded using OpenAI's embedding API
4. **Similarity Graph**: Similar entities across chunks are linked based on embedding similarity
5. **Cluster Analysis**: Entity clusters are identified and weighted using IDF
6. **Chunk Activation**: Chunk pairs are scored based on shared entity clusters
7. **Event Relationship Extraction**: LLM infers relationships between events in activated chunk pairs
8. **Event Graph**: A final event graph is constructed for efficient retrieval
9. **Query Processing**: Questions are embedded and matched against event nodes
10. **Graph Traversal**: Related events are retrieved via graph edges
11. **Chunk Ranking**: Chunks are ranked and returned for answer generation

## API Reference

### EventAsIndex

The main class for building event-based indexes.

**Methods:**
- `process_all_chunks()`: Process all chunks in parallel
- `compute_similarity_edges(threshold, block_size)`: Compute entity similarity edges
- `activate_event(s)`: Compute chunk activation scores
- `update_event()`: Extract event relationships using LLM
- `event_sentecne_process()`: Process event sentence subgraph

### Retrieval Functions

- `get_target_chunk(question_em, ...)`: Retrieve top-K relevant chunks for a question

### Evaluation Functions

- `justdoit(ctx)`: Answer all questions in context
- `rate(answers, ground_truth, questions)`: Evaluate answer quality

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Citation

If you use this library in your research, please cite:

```bibtex
@software{eventgraphrag2024,
  title={EventGraphRAG: Event-based Graph Retrieval Augmented Generation},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/eventgraphrag}
}
```

## Acknowledgments

This project uses:
- OpenAI API for embeddings and language models
- NetworkX for graph operations
- ModelScope datasets for evaluation

## Contact

For questions or issues, please open an issue on GitHub or contact [your.email@example.com]
