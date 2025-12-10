"""Evaluation functions for EventGraphRAG."""

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

from ..retrieval.retriever import get_target_chunk
from ..utils.llm_utils import llm
from ..utils.text_utils import extract_json
from ..utils.prompts import ANSWER_PROMPT, JUDGE_PROMPT


class RAGContext:
    """Context for RAG evaluation."""

    def __init__(self, question_emb, questions_raw, answers, model):
        """Initialize RAG context.

        Args:
            question_emb: Question embeddings
            questions_raw: Raw question texts
            answers: Ground truth answers
            model: EventAsIndex model instance
        """
        self.question_emb = question_emb
        self.questions_raw = questions_raw
        self.answers = answers
        self.model = model


def justdoit(ctx: RAGContext) -> Tuple[List[str], List[List[int]]]:
    """Answer all questions in parallel.

    Args:
        ctx: RAG context with questions and model

    Returns:
        Tuple of (llm_answers, recall_lists)
    """
    def process_item(i):
        """Process single question index."""
        try:
            model = ctx.model
            chunks = model.chunks
            targetchunklist = get_target_chunk(
                event_sentencelist=model.event_sentencelist,
                event_sentencelist_em=model.event_sentencelist_em,
                event_sentencelistwithid=model.event_sentencelistwithid,
                G_eventsentence=model.G_eventsentence,
                question_em=ctx.question_emb[i]
            )

            evidencechunk = []
            for ii in targetchunklist:
                evidencechunk.append(chunks[ii])

            llm_answer = (extract_json(llm(
                ANSWER_PROMPT,
                f'Documents:{evidencechunk},Question:{ctx.questions_raw[i]}',
                model='gpt-4o-mini'
            ))['answer'])

            recall = targetchunklist
            return (i, llm_answer, recall)

        except Exception as e:
            print(f"Error processing question {i}: {e}")
            return (i, 'error', [])

    # Initialize result lists
    llmanswerlist = []
    recalllist = []

    # Parallel execution
    max_workers = 100
    total = len(ctx.questions_raw)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_item, i): i for i in range(total)}

        results = []
        for future in as_completed(futures):
            results.append(future.result())

    # Sort by original index
    results.sort(key=lambda x: x[0])

    # Split results into two lists
    llmanswerlist = [res[1] for res in results]
    recalllist = [res[2] for res in results]
    return llmanswerlist, recalllist


def rate(llmanswerlist: List[str], answers: List[str], questionlist: List[str]) -> float:
    """Rate LLM answers against ground truth.

    Args:
        llmanswerlist: List of LLM answers
        answers: List of ground truth answers
        questionlist: List of questions

    Returns:
        Average score (0-1)
    """
    def process_item(i):
        """Process single rating."""
        try:
            if llmanswerlist[i] == 'error':
                return 'erro'
            else:
                a = (f"question:{questionlist[i]}\n Right answer:{answers[i]}\n "
                     f"Bot Response:{llmanswerlist[i]}\n")
                result = extract_json(llm(JUDGE_PROMPT, a))['rating']
                return result
        except Exception as e:
            print(f"Error processing item {i}: {e}")
            return None

    # Parallel execution
    score = []
    max_workers = 100

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_item, i): i for i in range(len(questionlist))}

        for future in as_completed(futures):
            i = futures[future]
            try:
                res = future.result()
                score.append((i, res))
            except Exception as e:
                print(f"Error getting result for item {i}: {e}")
                score.append((i, None))

    # Sort by original order
    score.sort(key=lambda x: x[0])
    score = [item[1] for item in score if item[1] != 'erro']

    return sum(score) / len(score)
