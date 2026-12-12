# 1. Retreive from ChromaDB using vector similarity search from embedidngs stored data\chroma-chunk-embed and the query (SIMPLE RAG)
# 
import os
import sys
from pathlib import Path

# Add src directory to path for imports
current_dir = Path(__file__).parent  # src/module_7
src_dir = current_dir.parent  # src
sys.path.insert(0, str(src_dir))

import faiss
from typing import List, Dict, Any, Set, Optional, Tuple
import torch
import json
import argparse
import math
from typing import Dict, Optional, Tuple
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer,CrossEncoder
from module_4.embedding_FAISS import load_faiss, normalize_embeddings, search_faiss_by_query
from config import *

DEFAULT_TOP_K = 10000
FINAL_TOP_N = 10

def retrieve_from_faiss(
    query: str,
    faiss_path: str = DEFAULT_FAISS_PATH,
    index_file: str = DEFAULT_FAISS_INDEX_FILE,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    top_k: int = DEFAULT_TOP_K
) -> List[Dict[str, Any]]:
    print(f"Loading FAISS index from {faiss_path}, file: {index_file}")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(embed_model_name, device=device)

    index, id_map, texts, meta = load_faiss(faiss_path, index_file)
    results = search_faiss_by_query(query, model, index, id_map, texts, top_k)
    print(f"Retrieved {len(results)} chunks from FAISS for query: {query}")

    return results

def rerank_with_crossencoder(
    candidates: List[Dict[str, Any]],
    query: str | None,
    top_n: int,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict[str, Any]]:
    """
    Rerank `candidates` (list of dicts containing at least 'id' and 'text') using a CrossEncoder.
    - If query is provided: scores = cross_encoder(query, candidate_text).
    - If query is None: fallback to returning top_n by existing 'score' key (if present).
    Returns: list of candidate dicts sorted by final score (desc) and limited to top_n.
    Each returned dict will have a new key 'cross_score' when query is provided.
    """
    if not candidates:
        return []
    for c in candidates:
        if "id" not in c and "orig_id" not in c:
            raise ValueError("Each candidate must contain an 'id' or 'orig_id' field.")
        if "text" not in c:
            raise ValueError("Each candidate must contain a 'text' field.")
    # normalize id key
    for c in candidates:
        if "id" not in c and "orig_id" in c:
            c["id"] = c.pop("orig_id")

    if query is None:
        # fallback: use existing 'score' field
        if any("score" in c for c in candidates):
            sorted_by_score = sorted(candidates, key=lambda x: x.get("score", 0.0), reverse=True)
            return sorted_by_score[:top_n]
        else:
            # If no scores, just return first top_n
            return candidates[:top_n]

    # Use CrossEncoder to compute relevance scores
    model = CrossEncoder(model_name)  # automatically downloads model if absent
    pairs = [(query, c["text"]) for c in candidates]
    cross_scores = model.predict(pairs, show_progress_bar=False)  # returns numpy array-like

    # attach scores and sort
    for c, s in zip(candidates, cross_scores):
        c["cross_score"] = float(s)

    candidates_sorted = sorted(candidates, key=lambda x: x["cross_score"], reverse=True)
    return candidates_sorted[:top_n]

def get_intersection(
    filtered_ids: List[str],
    retrieved_chunks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Get intersection of retrieved chunks and valid IDs.
    
    Args:
        filtered_ids: List of valid chunk IDs
        retrieved_chunks: List of retrieved chunk dictionaries with 'id' field
    """
    retrieved_chunks_dict = {
        str(item.get("orig_id")).strip(): {
            "id": str(item.get("orig_id")).strip(),
            "score": item.get("score"),
            "text": item.get("text")
        }
        for item in retrieved_chunks
        if item.get("orig_id") is not None
    }

    # print(f"Total retrieved chunks count: {retrieved_chunks_dict} before applying filtered IDs.")
    
    intersection = []
    for fid in filtered_ids:
        # print(f"Checking filtered id: {fid}")
        new_fid = str(fid).strip()
        # print(retrieved_chunks_dict.keys())
        if new_fid in retrieved_chunks_dict.keys():
            intersection.append(retrieved_chunks_dict[fid])
    print(f"Filtered retrieved chunks count: {len(intersection)} after applying filtered IDs.")
    return intersection

def retrieve_from_filter_output(
    query: str,
    module_7_filter_output: Dict[str, Any],
    index_file: str = DEFAULT_FAISS_INDEX_FILE,
    faiss_path: str = DEFAULT_FAISS_PATH,
    final_top_n: int = FINAL_TOP_N,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
) -> List[Dict[str, Any]]:
    """
    Retrieve and rerank chunks based on query and filter output.
    
    Args:
        query: Query string
        module_7_filter_output: Output from module 7 filter step
        index_file: FAISS index file name
        faiss_path: Path to FAISS index directory
        device: Device to use
        final_top_n: Number of top chunks to return after reranking
        embed_model_name: Embedding model name for retrieval
    """

    retrieved_chunks = retrieve_from_faiss(
        query=query,
        faiss_path=faiss_path,
        index_file=index_file,
        embed_model_name=embed_model_name,
        top_k=DEFAULT_TOP_K
    )

    filter_output = module_7_filter_output.get("filter_output", {})
    all_filtered_ids = []
    temporal_dict = {}

    for hop_id, hop_data in filter_output.items():
        spans = hop_data.get("span", [])
        flows = hop_data.get("flow", [])

        all_filtered_ids.extend(spans)
        all_filtered_ids.extend(flows)

        temporals = hop_data.get("temporal", [])
        cleaned_temporals = [t for t in temporals if isinstance(t, list) and len(t) > 0]

        if cleaned_temporals:
            temporal_dict[hop_id] = cleaned_temporals

    filtered_chunks = get_intersection(all_filtered_ids, retrieved_chunks)

    re_ranked_chunks = rerank_with_crossencoder(
        candidates=filtered_chunks,
        query=query,
        top_n=final_top_n,
        model_name=DEFAULT_CE_MODEL)
    
    return {
        "results": re_ranked_chunks,
        "temporal": temporal_dict
    }

def load_json_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    """CLI wrapper: parse file path, load filter output, run retrieval pipeline."""
    parser = argparse.ArgumentParser(description="Run FAISS + Filter Output RAG Pipeline")
    parser.add_argument(
        "--filter_output_path",
        type=str,
        required=True,
        help="Path to module_7_filter_output JSON file"
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Query string for retrieval"
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Loading filter output from:", args.filter_output_path)
    print("=" * 80)

    module_7_filter_output = load_json_file(args.filter_output_path)

    print("Running retrieval + reranking pipeline...")
    print("- Query:", args.query)
    print()

    results = retrieve_from_filter_output(
        query=args.query,
        module_7_filter_output=module_7_filter_output,
        index_file=DEFAULT_FAISS_INDEX_FILE,
        faiss_path=DEFAULT_FAISS_PATH,
        final_top_n=FINAL_TOP_N,
        embed_model_name=DEFAULT_EMBED_MODEL
    )

    print("=" * 80)
    print("FINAL RERANKED RESULTS")
    print("=" * 80)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()