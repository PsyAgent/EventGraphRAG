"""Event-based graph index for retrieval."""

import re
import math
import numpy as np
import networkx as nx
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from .chunk_processor import process_chunk
from ..utils.llm_utils import llm, embedding
from ..utils.text_utils import extract_json
from ..utils.prompts import PROMPT_EVENT_RELATION_MULTI


def get_event_names(G, chunk_ids=None, node_type='event'):
    """Get event node names for specified chunks.

    Args:
        G: NetworkX graph
        chunk_ids: Chunk ID(s) to filter (int, list, or None for all)
        node_type: Node type to filter

    Returns:
        List of event node names
    """
    if chunk_ids is None:
        return [
            attr.get('name')
            for n, attr in G.nodes(data=True)
            if attr.get('type') == node_type
        ]
    else:
        if isinstance(chunk_ids, int):
            chunk_ids = [chunk_ids]

        return [
            attr.get('name')
            for n, attr in G.nodes(data=True)
            if attr.get('chunkid') in chunk_ids and attr.get('type') == node_type
        ]


def getidbyname_eventsentence(G, name):
    """Get event sentence node ID by name.

    Args:
        G: NetworkX graph
        name: Event sentence name

    Returns:
        Node ID or None
    """
    for x, arr in G.nodes(data=True):
        if arr.get('type') == 'event_sentence' and arr.get('name') == name:
            return x
    return None


class EventAsIndex:
    """Event-based index for document retrieval."""

    def __init__(self, chunks: List[str]):
        """Initialize EventAsIndex.

        Args:
            chunks: List of text chunks
        """
        self.G = nx.Graph()
        self.nodeid2name = {}
        self.nodelistid = []
        self.nodelist_embedding = []
        self.matches_node = []
        self.chunks_to_process = []
        self.G_eventsentence = None
        self.event_sentencelistwithid = []
        self.event_sentencelist_em = []
        self.event_sentencelist = []
        self.chunks = chunks
        self.errolist = []

    def process_all_chunks(self):
        """Process all chunks in parallel (without computing similarity)."""
        # Filter empty texts
        textswithid = [(x, y) for x, y in enumerate(self.chunks) if y]
        results = []

        with ThreadPoolExecutor(max_workers=100) as executor:
            futures = [
                executor.submit(process_chunk, text, chunkid)
                for chunkid, text in textswithid
            ]
            for future in as_completed(futures):
                results.append(future.result())

        # Extract initial error list
        errolist = []
        for r, chunk_id in results:
            if r == 'error':
                errolist.append(chunk_id)
            else:
                self.G = nx.compose(self.G, r["G"])
                self.nodeid2name.update(r["nodeid2name"])
                self.nodelistid.extend(r["nodelistid"])
                if len(self.nodelist_embedding) == 0:
                    self.nodelist_embedding = r["nodelist_embedding"]
                else:
                    self.nodelist_embedding = np.vstack([
                        self.nodelist_embedding,
                        r["nodelist_embedding"]
                    ])

        # Retry failed chunks up to 3 times
        max_retries = 3
        retry_count = 0
        while errolist and retry_count < max_retries:
            retry_count += 1
            print(f"🔄 Retry {retry_count}: Processing {len(errolist)} failed chunks")

            retry_texts = [(chunk_id, self.chunks[chunk_id]) for chunk_id in errolist]
            retry_results = []

            with ThreadPoolExecutor(max_workers=100) as executor:
                futures = [
                    executor.submit(process_chunk, text, chunkid)
                    for chunkid, text in retry_texts
                ]
                for future in as_completed(futures):
                    retry_results.append(future.result())

            new_errolist = []
            for r, chunk_id in retry_results:
                if r == 'error':
                    new_errolist.append(chunk_id)
                else:
                    self.G = nx.compose(self.G, r["G"])
                    self.nodeid2name.update(r["nodeid2name"])
                    self.nodelistid.extend(r["nodelistid"])
                    self.nodelist_embedding = np.vstack([
                        self.nodelist_embedding,
                        r["nodelist_embedding"]
                    ])

            errolist = new_errolist

        if errolist:
            print(f"⚠️ Max retries ({max_retries}) reached, {len(errolist)} chunks still failed")
            self.errolist = errolist
        else:
            print(f"✅ All data processed successfully (including retries)")

        print(f"Total nodes: {len(self.G.nodes)}")

    def retry_once(self):
        """Retry processing error list once."""
        if not self.errolist:
            print("⚠️ No error data to retry")
            return

        print(f"🔄 Retrying {len(self.errolist)} failed chunks")

        retry_texts = [(chunk_id, self.chunks[chunk_id]) for chunk_id in self.errolist]
        retry_results = []

        with ThreadPoolExecutor(max_workers=100) as executor:
            futures = [
                executor.submit(process_chunk, text, chunkid)
                for chunkid, text in retry_texts
            ]
            for future in as_completed(futures):
                retry_results.append(future.result())

        new_errolist = []
        for r, chunk_id in retry_results:
            if r == 'error':
                new_errolist.append(chunk_id)
            else:
                self.G = nx.compose(self.G, r["G"])
                self.nodeid2name.update(r["nodeid2name"])
                self.nodelistid.extend(r["nodelistid"])
                self.nodelist_embedding = np.vstack([
                    self.nodelist_embedding,
                    r["nodelist_embedding"]
                ])

        self.errolist = new_errolist

        if self.errolist:
            print(f"⚠️ After retry, {len(self.errolist)} chunks still failed")
        else:
            print(f"✅ Retry successful, all data processed")

    def compute_similarity_edges(self, threshold: float = 0.8, block_size: int = 1000):
        """Compute similarity edges in blocks.

        Args:
            threshold: Similarity threshold
            block_size: Number of nodes per block
        """
        emb = np.array(self.nodelist_embedding)
        n = len(emb)
        self.matches_node = []

        total_blocks = (n + block_size - 1) // block_size
        print(f"🚀 Computing node similarity: {n} nodes, {total_blocks} blocks, "
              f"block_size={block_size}, threshold={threshold}")

        for block_idx in range(total_blocks):
            start = block_idx * block_size
            end = min((block_idx + 1) * block_size, n)
            current_block_size = end - start

            if current_block_size <= 0:
                continue

            print(f"\n🔍 Processing block {block_idx + 1}/{total_blocks}: "
                  f"nodes [{start}, {end-1}], {current_block_size} nodes")

            block_emb = emb[start:end]

            print(f"  Computing similarity...")
            sim_block = np.dot(block_emb, emb.T)

            # Zero out diagonal
            np.fill_diagonal(sim_block, 0)
            print(f"  Similarity matrix computed: {sim_block.shape}")

            # Filter: similarity > threshold and target index > current index
            mask = (sim_block > threshold) & (
                np.arange(n) > np.arange(start, end)[:, np.newaxis]
            )
            rows, cols = np.where(mask)

            block_edges = []
            for r, c in zip(rows, cols):
                global_i = start + r
                global_j = c
                if global_i < global_j:
                    a = self.nodelistid[global_i]
                    b = self.nodelistid[global_j]
                    s = sim_block[r, c]
                    block_edges.append((a, b, float(s)))

            self.matches_node.extend(block_edges)
            for a, b, s in block_edges:
                self.G.add_edge(
                    a, b,
                    relationship='same_as',
                    type='node_node_simi',
                    score=s
                )

            print(f"  Block {block_idx + 1} done: {len(block_edges)} edges, "
                  f"total: {len(self.matches_node)}")

        print(f"\n✅ All blocks processed! Total similarity edges: {len(self.matches_node)}")

    def activate_event(self, s: float):
        """Calculate chunk activation based on inverse document frequency.

        Args:
            s: Activation threshold
        """
        similar_pairs = self.matches_node

        def get_chunk_id(node_id):
            match = re.match(r'node_(\d+)_\d+', node_id)
            return int(match.group(1)) if match else None

        def build_node_clusters(similar_pairs):
            """Build node clusters based on connected components."""
            graph = defaultdict(list)
            all_nodes = set()
            for a, b, _ in similar_pairs:
                graph[a].append(b)
                graph[b].append(a)
                all_nodes.add(a)
                all_nodes.add(b)

            visited = set()
            clusters = []
            for node in all_nodes:
                if node not in visited:
                    queue = deque([node])
                    visited.add(node)
                    cluster = [node]
                    while queue:
                        current = queue.popleft()
                        for neighbor in graph[current]:
                            if neighbor not in visited:
                                visited.add(neighbor)
                                cluster.append(neighbor)
                                queue.append(neighbor)
                    clusters.append(cluster)

            cluster_dict = {cluster[0]: cluster for cluster in clusters}
            return cluster_dict

        node_clusters = build_node_clusters(similar_pairs)
        print(f"Clusters generated: {len(node_clusters)} clusters")

        def compute_cluster_idf_weight(node_clusters, normalize_idf=True):
            """Compute IDF weight for clusters."""
            all_chunks = set()
            cluster_df = defaultdict(set)

            for core, nodes in node_clusters.items():
                for node in nodes:
                    chunk = get_chunk_id(node)
                    if chunk:
                        cluster_df[core].add(chunk)
                        all_chunks.add(chunk)

            total_chunks = len(all_chunks)
            if total_chunks == 0:
                return {}, 0

            raw_idf = {}
            for core, chunks in cluster_df.items():
                df = len(chunks)
                raw_idf[core] = math.log(total_chunks / (df + 1e-6))

            if normalize_idf and raw_idf:
                max_idf = max(raw_idf.values())
                min_idf = min(raw_idf.values())
                if max_idf == min_idf:
                    normalized_idf = {core: 0.5 for core in raw_idf}
                else:
                    normalized_idf = {
                        core: (idf_val - min_idf) / (max_idf - min_idf)
                        for core, idf_val in raw_idf.items()
                    }
                return normalized_idf, total_chunks
            else:
                return raw_idf, total_chunks

        cluster_weight, total_chunks = compute_cluster_idf_weight(node_clusters)
        print(f"\nCluster IDF weights (total chunks={total_chunks})")

        def compute_chunk_pair_activation(node_clusters, cluster_weight):
            """Compute activation values for chunk pairs."""
            cluster_to_chunks = {
                core: set(get_chunk_id(node) for node in nodes if get_chunk_id(node) is not None)
                for core, nodes in node_clusters.items()
            }

            all_chunks = set()
            for chunks in cluster_to_chunks.values():
                all_chunks.update(chunks)
            all_chunks = sorted(all_chunks)
            chunk_pairs = [
                (c1, c2)
                for i, c1 in enumerate(all_chunks)
                for c2 in all_chunks[i+1:]
            ]

            chunk_activation = {}
            for c1, c2 in chunk_pairs:
                shared_clusters = []
                for core, chunks in cluster_to_chunks.items():
                    if c1 in chunks and c2 in chunks:
                        shared_clusters.append(core)
                activation = sum(cluster_weight[core] for core in shared_clusters)
                chunk_activation[(c1, c2)] = activation

            return chunk_activation

        chunk_activation = compute_chunk_pair_activation(node_clusters, cluster_weight)
        filtered = {(c1, c2): val for (c1, c2), val in chunk_activation.items() if val > s}
        chunk_pairs_list = list(filtered.keys())

        self.chunks_to_process = chunk_pairs_list
        print(f"Chunk pairs to process: {len(chunk_pairs_list)}")

    def update_event(self):
        """Update event relationships for all chunk pairs."""
        with ThreadPoolExecutor(max_workers=100) as outer_executor:
            futures = [
                outer_executor.submit(self.update_event_one, chunk_pair)
                for chunk_pair in self.chunks_to_process
            ]

    def update_event_one(self, chunks_to_process):
        """Update events for one chunk pair.

        Args:
            chunks_to_process: Tuple of (chunk_id_1, chunk_id_2)
        """
        new_events_filtered = get_event_names(
            self.G,
            chunks_to_process[1],
            node_type='event_sentence'
        )
        old_events_filtered = get_event_names(
            self.G,
            chunks_to_process[0],
            node_type='event_sentence'
        )

        def process_eventa(eventa):
            """Process single event A against old event list."""
            try:
                context_dict = {
                    "EventA": eventa,
                    "EventListB": old_events_filtered,
                    "Context": f"{self.chunks[chunks_to_process[1]], self.chunks[chunks_to_process[0]]}"
                }

                output_list = extract_json(llm(PROMPT_EVENT_RELATION_MULTI, context_dict))

                strong_relations = [
                    (out['eventA'], out['eventB'], out)
                    for out in output_list
                    if out.get('relation_strength', 0) >= 5
                ]
                return strong_relations

            except Exception as e:
                print(f"Error processing eventa={eventa}: {e}")
                return []

        all_strong_relations = []
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [
                executor.submit(process_eventa, eventa)
                for eventa in new_events_filtered
            ]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    all_strong_relations.extend(result)

        print(f"Total strong relations found: {len(all_strong_relations)}")

        # Update graph structure
        for eventa, eventb, output in all_strong_relations:
            event1 = getidbyname_eventsentence(self.G, output['eventA'])
            event2 = getidbyname_eventsentence(self.G, output['eventB'])

            self.G.add_edge(
                event1,
                event2,
                relationship=output['relation_summary'],
                strength=output['relation_strength'],
                type='event_event_llm'
            )

    def event_sentecne_process(self):
        """Process event sentence nodes and create subgraph."""
        event_sentencenodes = [
            n for n, attr in self.G.nodes(data=True)
            if attr.get('type') == 'event_sentence'
        ]
        G_eventsentence = self.G.subgraph(event_sentencenodes)
        G_eventsentence = G_eventsentence.copy()
        print(f"Original nodes: {G_eventsentence.number_of_nodes()}, "
              f"edges: {G_eventsentence.number_of_edges()}")

        event_sentencelistwithid = []
        event_sentencelist = []
        for n, attr in G_eventsentence.nodes(data=True):
            event_sentencelistwithid.append({
                'name': attr.get('name', 'unnamed'),
                'id': n
            })
            sum_text = [attr.get('name')]
            sum_text.extend(attr.get('keyfacts'))
            event_sentencelist.append(str(sum_text))

        event_sentencelist_em = np.array(embedding(event_sentencelist))
        self.G_eventsentence = G_eventsentence
        self.event_sentencelistwithid = event_sentencelistwithid
        self.event_sentencelist_em = event_sentencelist_em
        self.event_sentencelist = event_sentencelist
