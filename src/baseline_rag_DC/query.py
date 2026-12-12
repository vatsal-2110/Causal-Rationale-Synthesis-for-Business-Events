#!/usr/bin/env python3
"""
RAG query script using Chroma ids as citations + MMR selection for diversity.
- Uses BAAI/bge-large-en-v1.5 for local embeddings (HF transformers).
- Uses OpenAI new client for chat responses (OpenAI >=1.0.0).
Run: python query_with_mmr.py
"""

import os
import re
import time
import random
from typing import List, Dict, Tuple

from dotenv import load_dotenv
load_dotenv()

# ---------- Config ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_DIR = os.getenv("CHROMA_DIR", "data/chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "support_dialogs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
TOP_K = int(os.getenv("TOP_K", "5"))               # final number of snippets to return
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "20"))  # how many candidates to fetch before MMR
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0")) # 0..1, higher -> more relevance, lower -> more diversity
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "3000"))

# ---------- Clients ----------
try:
    from openai import OpenAI
except Exception as e:
    raise RuntimeError("Please install openai>=1.0.0 (`pip install openai`) to use this script.") from e

if not OPENAI_API_KEY:
    print("Warning: OPENAI_API_KEY not set. LLM calls will fail if used.")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

try:
    import chromadb
    from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
except Exception as e:
    raise RuntimeError("Please install chromadb (`pip install chromadb`)") from e

client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(), tenant=DEFAULT_TENANT, database=DEFAULT_DATABASE)
try:
    collection = client.get_collection(COLLECTION_NAME)
except Exception:
    collection = client.get_or_create_collection(COLLECTION_NAME)

# ---------- Utilities ----------
def ensure_numpy(v):
    import numpy as _np
    return _np.asarray(v, dtype=_np.float32)

# ---------- Embedding helper ----------
def embed_query(query: str) -> List[float]:
    """
    Load BAAI/bge-large-en-v1.5 on first call (cached).
    Mean-pool + L2 normalize. Returns Python list of floats.
    """
    from transformers import AutoTokenizer, AutoModel
    import torch
    import numpy as np

    model_name = EMBED_MODEL

    if not hasattr(embed_query, "_hf_cache"):
        embed_query._hf_cache = {}

    cache = embed_query._hf_cache

    if model_name not in cache:
        print(f"[embed-query] Loading HF model/tokenizer for '{model_name}' ...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
        hf_model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hf_model.to(device)
        hf_model.eval()
        cache[model_name] = {"tokenizer": tokenizer, "model": hf_model, "device": device}

    tokenizer = cache[model_name]["tokenizer"]
    hf_model = cache[model_name]["model"]
    device = cache[model_name]["device"]

    toks = tokenizer([query], padding=True, truncation=True, max_length=512, return_tensors="pt")
    input_ids = toks["input_ids"].to(device)
    attention = toks["attention_mask"].to(device)

    with torch.no_grad():
        out = hf_model(input_ids=input_ids, attention_mask=attention, return_dict=True)
        token_embeddings = out.last_hidden_state  # (1, T, D)
        mask_expanded = attention.unsqueeze(-1).expand_as(token_embeddings).float()
        summed = torch.sum(token_embeddings * mask_expanded, dim=1)
        counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = summed / counts  # (1, D)
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

    emb = normalized.cpu().numpy()[0].astype(float)
    return emb.tolist()

# ---------- MMR selection ----------
def mmr_select(query_emb: List[float], candidate_embs: List[List[float]], candidate_indices: List[int], top_k: int, lambda_param: float) -> List[int]:
    """
    Performs MMR selection over candidate embeddings.
    - query_emb: numpy 1D
    - candidate_embs: list of numpy 1D vectors (same order as candidate_indices)
    - candidate_indices: list of original indices (0..N-1) corresponding to these embeddings
    Returns: list of indices (from candidate_indices) selected by MMR in chosen order, up to top_k items.
    """
    import numpy as np
    if len(candidate_embs) == 0:
        return []

    Q = ensure_numpy(query_emb).astype(np.float32)
    C = np.vstack([ensure_numpy(e).astype(np.float32) for e in candidate_embs])  # (N, D)

    # Normalize to unit vectors for cosine similarity
    def row_normalize(a):
        norms = np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
        return a / norms

    Cn = row_normalize(C)
    Qn = Q / (np.linalg.norm(Q) + 1e-12)

    # similarity to query
    sim_q = (Cn @ Qn).reshape(-1)  # (N,)

    selected = []
    remaining = list(range(Cn.shape[0]))

    # pick first as the highest relevant
    if len(remaining) == 0:
        return []
    first = int(np.argmax(sim_q[remaining]))
    first_idx = remaining[first]
    selected.append(first_idx)
    remaining.remove(first_idx)

    while len(selected) < min(top_k, Cn.shape[0]):
        mmr_scores = []
        for idx in remaining:
            # relevance
            rel = sim_q[idx]
            # redundancy = max similarity to already selected
            sim_to_selected = np.max(Cn[idx:idx+1] @ Cn[selected].T) if len(selected) > 0 else 0.0
            score = lambda_param * rel - (1.0 - lambda_param) * sim_to_selected
            mmr_scores.append((idx, float(score)))
        # choose best
        next_idx, _ = max(mmr_scores, key=lambda x: x[1])
        selected.append(next_idx)
        remaining.remove(next_idx)

    # map local indices back to candidate_indices (original positions)
    return [candidate_indices[i] for i in selected]

# ---------- Retrieval & normalization ----------
def retrieve_chunks(query_emb: List[float], candidate_k: int = CANDIDATE_K, where: dict = None) -> Tuple[List[Dict], List[List[float]]]:
    """
    Query Chroma and return candidate_k candidates + their embeddings if available.
    Returns (candidates_list, embeddings_list):
      - candidates_list: list of dicts {'id','text','metadata','distance'}
      - embeddings_list: list of embeddings (numpy arrays) in the same order, or [] if not available
    """
    if where and len(where) > 0:
        results = collection.query(query_embeddings=[query_emb], n_results=candidate_k, where=where)
    else:
        results = collection.query(query_embeddings=[query_emb], n_results=candidate_k)

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # normalize metadatas
    normalized_metas = []
    for md in metadatas:
        if md is None:
            normalized_metas.append({})
        elif isinstance(md, dict):
            normalized_metas.append(md)
        else:
            try:
                normalized_metas.append(dict(md))
            except Exception:
                normalized_metas.append({})

    candidates = []
    for i in range(len(ids)):
        candidates.append({
            "id": ids[i],
            "text": documents[i] if i < len(documents) else None,
            "metadata": normalized_metas[i] if i < len(normalized_metas) else {},
            "distance": distances[i] if i < len(distances) else None
        })

    # try to get embeddings: check if results included embeddings (some chroma builds may)
    emb_list = results.get("embeddings", [[]])
    if emb_list and len(emb_list) > 0 and len(emb_list[0]) == len(ids):
        # embeddings present
        embeddings = [ensure_numpy(e) for e in emb_list[0]]
        return candidates, embeddings

    # else, fetch embeddings via collection.get(ids=..., include=["embeddings"])
    try:
        if len(ids) > 0:
            get_out = collection.get(ids=ids, include=["embeddings"])
            emb_get = get_out.get("embeddings", [[]])[0]
            if emb_get and len(emb_get) == len(ids):
                embeddings = [ensure_numpy(e) for e in emb_get]
                return candidates, embeddings
    except Exception:
        pass

    # embeddings not available
    return candidates, []

# ---------- Dedup by id ----------
def dedupe_chunks(chunks: List[Dict], top_k: int) -> List[Dict]:
    seen = set()
    out = []
    for c in chunks:
        cid = c.get("id")
        if cid is None:
            text = c.get("text", "")
            cid = f"__no_id__:{hash(text)}"
        if cid in seen:
            continue
        seen.add(cid)
        out.append(c)
        if len(out) >= top_k:
            break
    return out

# ---------- Prompt builder ----------
def build_prompt(chunks: List[Dict], user_question: str, memory=None) -> Dict[str, str]:
    parts = []
    citations = []
    for c in chunks:
        cid = c.get("id", "unknown_id")
        text = c.get("text", "") or ""
        excerpt = text if len(text) <= 800 else text[:800] + " ...[truncated]"
        parts.append(f"[{cid}] {excerpt}")
        citations.append(cid)

    context = "\n\n---\n\n".join(parts)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[-MAX_CONTEXT_CHARS:]

    system = (
        "You are an assistant that answers questions ONLY using the provided context snippets. "
        "Do NOT hallucinate. If the answer is not present in the provided snippets, respond with exactly: I don't know. "
        "When you make a factual claim, append one or more snippet id citations in square brackets, e.g. [<snippet-id>]."
    )
    user = f"Context:\n{context}\n\nQuestion:\n{user_question}\n\n Memory (information of past queries and response) \n {memory} \n (Instructions: Answer concisely and include snippet id citations inline."

    return {"system": system, "user": user, "citations": citations}

# ---------- OpenAI chat call ----------
def call_chat(system: str, user: str, model: str = LLM_MODEL, max_tokens: int = 300) -> str:
    try:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=max_tokens
        )
    except Exception as e:
        raise RuntimeError(f"OpenAI chat call failed: {e}")

    try:
        content = resp.choices[0].message.content
        if isinstance(content, str):
            return content.strip()
        return str(content).strip()
    except Exception:
        try:
            content = resp["choices"][0]["message"]["content"]
            return content.strip()
        except Exception:
            try:
                content = resp.choices[0].text
                return content.strip()
            except Exception:
                return str(resp)

# ---------- Main pipeline with MMR ----------
def answer_query(question: str, memory = None, top_k: int = TOP_K, metadata_filter: dict = None, mmr_lambda: float = MMR_LAMBDA, candidate_k: int = CANDIDATE_K) -> Dict:
    q_emb = embed_query(question)
    candidates, cand_embs = retrieve_chunks(q_emb, candidate_k, where=metadata_filter)

    if not candidates:
        return {"answer": "I don't know (no relevant snippets found).", "retrieved": [], "citations": []}

    # If embeddings exist for candidates -> use MMR selection
    if cand_embs and len(cand_embs) >= 1:
        # cand_embs is list of numpy arrays in same order as candidates
        # candidate_indices are 0..N-1
        candidate_indices = list(range(len(cand_embs)))
        selected_local_indices = mmr_select(q_emb, cand_embs, candidate_indices, top_k=top_k, lambda_param=mmr_lambda)
        # map to chunk dicts preserving order
        selected_chunks = [candidates[i] for i in selected_local_indices]
    else:
        # fallback: no embeddings available - use distance ordering returned by Chroma
        # distances lower -> more similar (depending on Chroma's distance metric)
        # we will sort by 'distance' ascending and take top_k
        sorted_candidates = sorted(candidates, key=lambda x: (x.get("distance") is None, x.get("distance")))
        selected_chunks = sorted_candidates[:top_k]

    # dedupe by id and keep top_k
    deduped = dedupe_chunks(selected_chunks, top_k=top_k)
    prompt = build_prompt(deduped, question, memory=memory)
    answer = call_chat(prompt["system"], prompt["user"])

    # extract cited ids from answer, fallback to deduped ids
    cited_ids = re.findall(r"\[([0-9a-fA-F\-]{8,64})\]", answer)
    if not cited_ids:
        cited_ids = [c.get("id") for c in deduped]

    return {"answer": answer, "citations": cited_ids, "retrieved": deduped}

# ---------- REPL ----------
def repl():
    print("RAG REPL with MMR (id-based citations). Type 'quit' to exit.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit"):
            break
        dom = input("Optional domain filter (press enter to skip): ").strip()
        mf = {"domain": dom} if dom else None
        start = time.time()
        try:
            res = answer_query(q, memory = "no information", top_k=TOP_K, metadata_filter=mf, mmr_lambda=MMR_LAMBDA, candidate_k=CANDIDATE_K)
        except Exception as e:
            print("Error during answer_query:", e)
            continue
        elapsed = time.time() - start
        print(f"\n(Elapsed: {elapsed:.2f}s)\n=== Answer ===")
        print(res["answer"])
        print("\n=== Citations (ids) ===")
        for c in res["citations"]:
            print(f"[{c}]")
        print("\n=== Retrieved snippets (ids & distance & excerpt) ===")
        for idx, r in enumerate(res["retrieved"]):
            print(f"{idx+1}. id={r.get('id')} dist={r.get('distance')}")
            txt = r.get("text") or ""
            print(txt[:400] + ("..." if len(txt) > 400 else ""))
            print("--------------------------------")
    print("Bye.")

# ---------- Entry ----------
if __name__ == "__main__":
    repl()
