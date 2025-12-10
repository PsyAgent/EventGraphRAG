"""
Full evaluation example using MemoryAgentBench dataset.

This script replicates the original main.py functionality:
1. Load dataset from ModelScope
2. Process chunks and build event graph
3. Answer questions
4. Evaluate performance over multiple runs
"""

import numpy as np
from eventgraphrag import EventAsIndex
from eventgraphrag.utils.text_utils import split_text_by_tokens_preserve_sentences
from eventgraphrag.utils.llm_utils import embedding
from eventgraphrag.evaluation import RAGContext, justdoit, rate


def main():
    print("=" * 80)
    print("EventGraphRAG Full Evaluation Example")
    print("=" * 80)

    # Step 1: Load dataset
    print("\n[Step 1] Loading dataset from ModelScope...")
    try:
        from modelscope.msdatasets import MsDataset
        ds = MsDataset.load('AI-ModelScope/MemoryAgentBench')
        print("✓ Dataset loaded successfully")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please install modelscope: pip install modelscope")
        return

    # Step 2: Prepare data
    print("\n[Step 2] Preparing data...")
    text = ds['Accurate_Retrieval']['context'][0]
    questions = ds['Accurate_Retrieval']['questions'][0]
    answers = ds['Accurate_Retrieval']['answers'][0]
    print(f"✓ Text length: {len(text)} characters")
    print(f"✓ Questions: {len(questions)}")

    # Step 3: Chunk text
    print("\n[Step 3] Chunking text...")
    chunks = split_text_by_tokens_preserve_sentences(text, max_tokens=512, model="gpt-4o-mini")
    print(f"✓ Created {len(chunks)} chunks")

    # Step 4: Build event graph index
    print("\n[Step 4] Building event graph index...")
    print("This may take several minutes depending on the text size...")

    model = EventAsIndex(chunks)

    print("  - Processing all chunks...")
    model.process_all_chunks()

    print("  - Computing similarity edges...")
    model.compute_similarity_edges(threshold=0.8)

    print("  - Activating events...")
    model.activate_event(s=1.5)

    print("  - Updating event relationships...")
    model.update_event()

    print("  - Processing event sentences...")
    model.event_sentecne_process()

    print(f"✓ Event graph built:")
    print(f"  - Total nodes: {len(model.G.nodes)}")
    print(f"  - Total edges: {len(model.G.edges)}")
    print(f"  - Event sentences: {len(model.event_sentencelist)}")

    # Step 5: Embed questions
    print("\n[Step 5] Embedding questions...")
    questionlist_em = np.array(embedding(questions))
    print(f"✓ Generated embeddings: {questionlist_em.shape}")

    # Step 6: Create RAG context
    print("\n[Step 6] Creating RAG context...")
    ctx = RAGContext(
        question_emb=questionlist_em,
        questions_raw=questions,
        answers=answers,
        model=model
    )
    print("✓ RAG context created")

    # Step 7: Run evaluation multiple times
    print("\n[Step 7] Running evaluation (10 iterations)...")
    print("This will take some time as it generates answers for all questions...")
    print("-" * 80)

    rate_10 = []
    for i in range(10):
        print(f"\nIteration {i+1}/10:")

        # Answer questions
        print("  - Generating answers...")
        llmanswerlist, recalllist = justdoit(ctx)

        # Evaluate
        print("  - Evaluating answers...")
        sumscore = rate(llmanswerlist, answers, questions)
        rate_10.append(sumscore)

        print(f"  ✓ Score: {sumscore:.4f}")

    # Step 8: Calculate final results
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Individual scores: {[f'{s:.4f}' for s in rate_10]}")
    print(f"Average score: {sum(rate_10)/len(rate_10):.4f}")
    print(f"Min score: {min(rate_10):.4f}")
    print(f"Max score: {max(rate_10):.4f}")
    print(f"Std deviation: {np.std(rate_10):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    import os
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY environment variable not set!")
        print("Please set it using: export OPENAI_API_KEY=your_api_key")
        exit(1)

    main()
