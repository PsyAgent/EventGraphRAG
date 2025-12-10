"""Retrieval functions for EventGraphRAG."""

import copy
import numpy as np
from typing import List, Tuple, Dict


def get_sco(node_id: str, event_sentencelistwithid: List[Dict]) -> float:
    """Get score for a node ID.

    Args:
        node_id: Node ID to look up
        event_sentencelistwithid: List of event sentence dicts with id and score

    Returns:
        Score value or None
    """
    for i in event_sentencelistwithid:
        if i['id'] == node_id:
            return i['score']
    return None


def get_neighbors_with_edges(G, node):
    """Get neighbors of a node with edge attributes.

    Args:
        G: NetworkX graph
        node: Node ID

    Returns:
        List of dicts with neighbor and edge_attrs
    """
    neighbors_with_edges = []
    for u, v, attrs in G.edges(node, data=True):
        neighbors_with_edges.append({
            "neighbor": v,
            "edge_attrs": attrs
        })
    return neighbors_with_edges


def get_neighers_incluedstrength(G, node_id: str, event_sentencelistwithid: List[Dict]):
    """Get neighbors with strength scores.

    Args:
        G: NetworkX graph
        node_id: Target node ID
        event_sentencelistwithid: List of event sentence dicts

    Returns:
        List of (neighbor_id, combined_score) tuples sorted by score
    """
    neighbors = get_neighbors_with_edges(G, node_id)

    neighborslist = [
        (i['neighbor'], get_sco(i['neighbor'], event_sentencelistwithid), i['edge_attrs']['strength'])
        for i in neighbors
    ]
    neighborslist = [(item[0], item[1] * item[2] * 0.1) for item in neighborslist]

    neighborslist = sorted(neighborslist, key=lambda x: x[1], reverse=True)
    return neighborslist


def topK_unique_chunks(event_list: List[Tuple], K: int = 10) -> List[int]:
    """Get top K unique chunks from event list.

    Args:
        event_list: List of (event_sentence_id, score) tuples
        K: Number of unique chunks to return

    Returns:
        List of unique chunk IDs sorted by score
    """
    top_chunks = []
    seen_chunks = set()

    for event_id, score in event_list:
        chunk_id = int(event_id.split('_')[2])  # Extract from 'event_sentence_13_3'
        if chunk_id not in seen_chunks:
            top_chunks.append(chunk_id)
            seen_chunks.add(chunk_id)
        if len(top_chunks) >= K:
            break

    return top_chunks


def get_target_chunk(
    question_em,
    event_sentencelist_em,
    event_sentencelistwithid,
    event_sentencelist,
    G_eventsentence,
    K: int = 10
) -> List[int]:
    """Get target chunks for a question.

    Args:
        question_em: Question embedding vector
        event_sentencelist_em: Event sentence embeddings matrix
        event_sentencelistwithid: List of event sentence dicts
        event_sentencelist: List of event sentence texts
        G_eventsentence: Event sentence graph
        K: Number of chunks to return

    Returns:
        List of target chunk IDs
    """
    deep_copied_list = copy.deepcopy(event_sentencelistwithid)

    sco = np.dot(question_em, event_sentencelist_em.T)
    for i in range(len(event_sentencelist)):
        event_sentencelistwithid[i]['score'] = sco[i]

    for e in event_sentencelistwithid:
        e['chunkid'] = int(e['id'].split('_')[2])

    top3_indices = np.argpartition(sco, -3)[-3:]

    target = []
    for i in top3_indices:
        target.extend([(event_sentencelistwithid[i]['id'], event_sentencelistwithid[i]['score'])])
        neighbers = get_neighers_incluedstrength(
            G_eventsentence,
            event_sentencelistwithid[i]['id'],
            event_sentencelistwithid
        )
        target.extend(neighbers)

        target = list(set(target))
        target = sorted(target, key=lambda x: x[1], reverse=True)

    targetchunklist = topK_unique_chunks(target, K=K)

    event_sentencelistwithid = sorted(
        event_sentencelistwithid,
        key=lambda x: x['score'],
        reverse=True
    )

    if len(targetchunklist) < K:
        for i in event_sentencelistwithid:
            if i['chunkid'] not in targetchunklist:
                targetchunklist.append(i['chunkid'])
            if len(targetchunklist) >= K:
                break

    return targetchunklist
