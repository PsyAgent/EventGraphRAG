"""Chunk processor for parallel processing."""

import numpy as np
import networkx as nx
from ..utils.llm_utils import embedding
from ..utils.text_utils import extract_json
from ..utils.prompts import PROMPT_NER_STRICT_OUTPUT_MEANINGFUL, TEXT2EVENT_SENTENCE_PROMPT
from ..utils.llm_utils import llm
from ..utils.text_utils import flatten_list


def text2node(text: str):
    """Extract entity nodes from text.

    Args:
        text: Input text

    Returns:
        List of entity nodes
    """
    nodelist = extract_json(llm(PROMPT_NER_STRICT_OUTPUT_MEANINGFUL, text))
    nodelist = list(set(nodelist['entity']))
    nodelist = flatten_list(nodelist)
    return nodelist


def text2eventsentence(text: str):
    """Extract event sentences from text.

    Args:
        text: Input text

    Returns:
        Dictionary of event sentences
    """
    output = extract_json(llm(TEXT2EVENT_SENTENCE_PROMPT, text))
    return output


def process_chunk(text: str, chunkid: int):
    """Process a single chunk: extract nodes and events.

    Args:
        text: Chunk text
        chunkid: Chunk ID

    Returns:
        Tuple of (result dict or 'error', chunkid)
    """
    try:
        nodelist = text2node(text)
        event_sentence = text2eventsentence(text)
        nodelist_e = np.array(embedding(nodelist))

        G = nx.Graph()
        nodeid2name = {}

        # Add element nodes
        new_node_ids = []
        for i, node in enumerate(nodelist):
            node_id = f"node_{chunkid}_{i}"
            G.add_node(node_id, type='element', chunkid=chunkid, name=node)
            nodeid2name[node_id] = node
            new_node_ids.append(node_id)

        # Add event sentence nodes
        for n, x in enumerate(event_sentence.values()):
            node_id = f"event_sentence_{chunkid}_{n}"
            G.add_node(
                node_id,
                type='event_sentence',
                chunkid=chunkid,
                name=x['summary'],
                keyfacts=x['keyfacts']
            )
            nodeid2name[node_id] = x['summary']

        print(f"✅ Chunk {chunkid} processed: {len(G.nodes)} nodes")
        return [{
            "G": G,
            "nodeid2name": nodeid2name,
            "nodelistid": new_node_ids,
            "nodelist_embedding": nodelist_e,
        }, chunkid]
    except Exception as e:
        print(f"❌ Chunk {chunkid} processing failed: {e}")
        return ['error', chunkid]
