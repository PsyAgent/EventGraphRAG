"""
Basic usage example for EventGraphRAG.

This script demonstrates how to:
1. Load and process a document
2. Build an event graph index
3. Retrieve relevant chunks for questions
4. Generate answers using the retrieved context
"""

import numpy as np
from eventgraphrag import EventAsIndex
from eventgraphrag.utils.text_utils import split_text_by_tokens_preserve_sentences
from eventgraphrag.utils.llm_utils import llm, embedding
from eventgraphrag.utils.prompts import ANSWER_PROMPT
from eventgraphrag.utils.text_utils import extract_json
from eventgraphrag.retrieval import get_target_chunk


def main():
    # Sample document text
    text = """
    In 2024, John Smith founded TechCorp, a startup focused on AI technology.
    The company raised $5 million in seed funding from venture capital firms.
    Later that year, TechCorp released their first product, an AI chatbot called ChatAssist.
    The product gained 10,000 users in the first month.

    In early 2025, TechCorp hired Sarah Johnson as CTO to lead the engineering team.
    Sarah previously worked at Google for 5 years on machine learning projects.
    Under her leadership, the team grew from 5 to 20 engineers.

    By mid-2025, TechCorp announced a partnership with Microsoft to integrate ChatAssist
    into Microsoft's productivity suite. This partnership boosted TechCorp's valuation
    to $50 million. The company continued to expand, opening offices in New York and London.
    """

    print("=" * 80)
    print("EventGraphRAG Basic Usage Example")
    print("=" * 80)

    # Step 1: Chunk the text
    print("\n[Step 1] Chunking text...")
    chunks = split_text_by_tokens_preserve_sentences(text, max_tokens=512)
    print(f"✓ Created {len(chunks)} chunks")

    # Step 2: Build event graph index
    print("\n[Step 2] Building event graph index...")
    model = EventAsIndex(chunks)

    print("  - Processing chunks (extracting events and entities)...")
    model.process_all_chunks()

    print("  - Computing similarity edges...")
    model.compute_similarity_edges(threshold=0.8, block_size=1000)

    print("  - Activating events (computing chunk relevance)...")
    model.activate_event(s=1.5)

    print("  - Updating event relationships...")
    model.update_event()

    print("  - Processing event sentence graph...")
    model.event_sentecne_process()

    print(f"✓ Event graph built with {len(model.G.nodes)} nodes and {len(model.G.edges)} edges")

    # Step 3: Prepare questions
    print("\n[Step 3] Preparing questions...")
    questions = [
        "Who founded TechCorp and when?",
        "What product did TechCorp release?",
        "Who is the CTO of TechCorp?",
        "What partnership did TechCorp announce?"
    ]

    print(f"✓ Prepared {len(questions)} questions")

    # Embed questions
    print("  - Embedding questions...")
    question_embeddings = np.array(embedding(questions))
    print(f"✓ Generated embeddings with shape {question_embeddings.shape}")

    # Step 4: Retrieve and answer questions
    print("\n[Step 4] Retrieving relevant chunks and generating answers...")
    print("-" * 80)

    for i, question in enumerate(questions):
        print(f"\nQuestion {i+1}: {question}")

        # Retrieve relevant chunks
        target_chunks = get_target_chunk(
            question_em=question_embeddings[i],
            event_sentencelist=model.event_sentencelist,
            event_sentencelist_em=model.event_sentencelist_em,
            event_sentencelistwithid=model.event_sentencelistwithid,
            G_eventsentence=model.G_eventsentence,
            K=10
        )

        # Get actual chunk texts
        retrieved_texts = [chunks[idx] for idx in target_chunks]
        print(f"Retrieved {len(retrieved_texts)} relevant chunks")

        # Generate answer using LLM
        try:
            answer_dict = extract_json(llm(
                ANSWER_PROMPT,
                f'Documents:{retrieved_texts},Question:{question}',
                model='gpt-4o-mini'
            ))

            if answer_dict and 'answer' in answer_dict:
                print(f"Answer: {answer_dict['answer']}")
                if 'reason' in answer_dict:
                    print(f"Reasoning: {answer_dict['reason'][:200]}...")
            else:
                print("Answer: (Unable to generate answer)")
        except Exception as e:
            print(f"Error generating answer: {e}")

    print("\n" + "=" * 80)
    print("Example completed!")
    print("=" * 80)


if __name__ == "__main__":
    # Make sure you have set OPENAI_API_KEY environment variable
    import os
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY environment variable not set!")
        print("Please set it using: export OPENAI_API_KEY=your_api_key")
        exit(1)

    main()
