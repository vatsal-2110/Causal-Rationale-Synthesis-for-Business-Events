#!/usr/bin/env python3
"""
Import-safe Local Hybrid RAG Query Script.

Usage:
 - Run interactively: python query_local_hybrid_fixed.py
 - Import and call from other code:
     from query_local_hybrid_fixed import answer_query
     res = answer_query("Where is my order?")
"""

import os
import re
import time
import json
import random
from typing import List, Dict, Tuple, Optional
from dotenv import load_dotenv
load_dotenv()

# -------- CONFIG (resolve to absolute paths to avoid cwd issues) -------
WHOOSH_DIR = os.path.abspath(os.path.expanduser(os.getenv("WHOOSH_DIR", "data/db_baseline_2/whoosh_index")))
CHROMA_DIR = os.path.abspath(os.path.expanduser(os.getenv("CHROMA_DIR", "data/chromadb")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "support_dialogs")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "50"))
TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "50"))
RRK = int(os.getenv("RRK", "60"))
FINAL_K = int(os.getenv("FINAL_K", "30"))
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.7"))
MMR_TOP_K = int(os.getenv("MMR_TOP_K", "5"))
MIN_NEW_WORDS = int(os.getenv("MIN_NEW_WORDS", "5"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "3000"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ---- lazy-initialized globals ----
_whoosh_ix = None
_whoosh_text_field = None
_chroma_client = None
_collection = None
_openai_client = None

# ---- imports that may be heavy; import on init ----
def init():
    """
    Initialize clients and indexes. Safe to call multiple times.
    This is done lazily so importing the module doesn't immediately depend
    on the current working directory / env.
    """
    global _whoosh_ix, _whoosh_text_field, _chroma_client, _collection, _openai_client

    if _whoosh_ix is not None and _collection is not None and _openai_client is not None:
        return  # already initialized

    # ---- open OpenAI client (optional) ----
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("Install openai (`pip install openai`)") from e
    _openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

    # ---- chromadb client ----
    try:
        import chromadb
        from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
    except Exception as e:
        raise RuntimeError("Install chromadb (`pip install chromadb`)") from e

    # create persistent client
    _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(), tenant=DEFAULT_TENANT, database=DEFAULT_DATABASE)
    try:
        _collection = _chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        _collection = _chroma_client.get_or_create_collection(COLLECTION_NAME)

    # ---- whoosh index ----
    try:
        from whoosh import index as whoosh_index
        from whoosh.qparser import QueryParser
    except Exception as e:
        raise RuntimeError("Install whoosh (`pip install whoosh`)") from e

    if not whoosh_index.exists_in(WHOOSH_DIR):
        # give a helpful error
        raise RuntimeError(f"Whoosh index not found at {WHOOSH_DIR}. Run ingest first from the expected working directory.")
    _whoosh_ix = whoosh_index.open_dir(WHOOSH_DIR)

    # determine usable text field in whoosh schema
    schema_fields = list(_whoosh_ix.schema.names())
    # prefer these names in order; this avoids KeyError when schema uses 'text' instead of 'content'
    preferred = ["content", "text", "body", "document", "doc", "raw", "message", "span_text"]
    chosen = None
    for p in preferred:
        if p in schema_fields:
            chosen = p
            break
    # if none of the preferred fields exist, pick the first TEXT-like field from schema
    if not chosen:
        # try to find any field that's of type TEXT
        for fname in schema_fields:
            try:
                fobj = _whoosh_ix.schema[fname]
                # whoosh 'TEXT' type has attribute 'format', we heuristically accept many
                # but avoid ID-only fields.
                if getattr(fobj, "format", None) is not None or hasattr(fobj, "scorable"):
                    chosen = fname
                    break
            except Exception:
                continue
    if not chosen:
        raise RuntimeError(f"Whoosh index at {WHOOSH_DIR} does not contain a usable text field. Schema fields: {schema_fields}")
    _whoosh_text_field = chosen
    print(f"[init] whoosh text field set to '{_whoosh_text_field}' (schema fields: {schema_fields})")

# ---- embedding helper (single query) ----
def embed_query(query: str) -> List[float]:
    # local import to avoid heavy cost at module import
    from transformers import AutoTokenizer, AutoModel
    import torch
    model_name = EMBED_MODEL
    if not hasattr(embed_query, "_cache"):
        embed_query._cache = {}
    cache = embed_query._cache
    if model_name not in cache:
        print(f"[embed_query] loading {model_name} ...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        cache[model_name] = {"tokenizer": tokenizer, "model": model, "device": device}
    tokenizer = cache[model_name]["tokenizer"]
    model = cache[model_name]["model"]
    device = cache[model_name]["device"]

    toks = tokenizer([query], padding=True, truncation=True, max_length=512, return_tensors="pt")
    input_ids = toks["input_ids"].to(device)
    attention = toks["attention_mask"].to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention, return_dict=True)
        token_embeddings = out.last_hidden_state
        mask_expanded = attention.unsqueeze(-1).expand_as(token_embeddings).float()
        summed = (token_embeddings * mask_expanded).sum(dim=1)
        counts = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
    emb = normalized.cpu().numpy()[0].astype(float)
    return emb.tolist()

# ---- Whoosh BM25 (uses detected text field) ----
def bm25_search(query: str, top_k: int = TOP_K_SPARSE) -> List[str]:
    # ensure initialized
    init()
    from whoosh.qparser import QueryParser
    parser = QueryParser(_whoosh_text_field, schema=_whoosh_ix.schema)
    q = parser.parse(query)
    with _whoosh_ix.searcher() as s:
        results = s.search(q, limit=top_k)
        # try to read a few common id fields; fallback to stored 'id' or first stored field
        ids = []
        for hit in results:
            # try multiple possible id-like keys
            for candidate in ("span_id", "id", "doc_id", "uid"):
                if candidate in hit.fields():
                    ids.append(hit[candidate])
                    break
            else:
                # if none found, try to return the document number or the unique key if stored
                try:
                    # some indices might store primary id under a different key
                    fkeys = hit.fields().keys()
                    if fkeys:
                        # pick the first stored field as a fallback id
                        first_key = next(iter(fkeys))
                        ids.append(hit[first_key])
                    else:
                        ids.append(str(hit.docnum))
                except Exception:
                    ids.append(str(hit.docnum))
    print(f"[bm25] found {len(ids)} ids (using field '{_whoosh_text_field}')")
    return ids

# ---- Chroma dense ----
def dense_search(query_emb: List[float], top_k: int = TOP_K_DENSE, where: dict = None) -> List[str]:
    init()
    try:
        if where and len(where) > 0:
            res = _collection.query(query_embeddings=[query_emb], n_results=top_k, where=where)
        else:
            res = _collection.query(query_embeddings=[query_emb], n_results=top_k)
    except Exception as e:
        print("[dense_search] Chroma query failed:", e)
        return []
    ids = []
    if isinstance(res, dict):
        ids = res.get("ids") or []
        if isinstance(ids, list) and len(ids) and isinstance(ids[0], list):
            ids = ids[0]
    print(f"[dense] found {len(ids)} ids")
    return ids

# ---- safe fetch docs & embeddings ----
def fetch_docs_and_embs(ids: List[str]) -> Tuple[List[Dict], List]:
    init()
    if not ids:
        return [], []
    try:
        out = _collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    except Exception as e:
        print("[fetch_docs_and_embs] collection.get failed:", e)
        return [], []
    def _safe_first(v):
        if v is None:
            return []
        if isinstance(v, list) and len(v) and isinstance(v[0], list):
            return v[0]
        if isinstance(v, list):
            return v
        return []
    docs = _safe_first(out.get("documents"))
    metas = _safe_first(out.get("metadatas"))
    embs = _safe_first(out.get("embeddings"))
    results = []
    for i, _id in enumerate(ids):
        txt = docs[i] if i < len(docs) else None
        md = metas[i] if i < len(metas) else ({} if metas is not None else {})
        emb = embs[i] if i < len(embs) else None
        results.append({"id": _id, "text": txt, "metadata": md or {}, "embedding": emb, "distance": None})
    return results, embs

# ---- RRF fusion ----
def rrf_combine(list_of_ranked_ids: List[List[str]], k_rrf: int = RRK, top_k: int = FINAL_K) -> List[str]:
    scores = {}
    for ranked in list_of_ranked_ids:
        if not ranked:
            continue
        for idx, _id in enumerate(ranked):
            rank = idx + 1
            scores.setdefault(_id, 0.0)
            scores[_id] += 1.0 / (k_rrf + rank)
    sorted_ids = sorted(scores.items(), key=lambda x: -x[1])
    ids = [i for i, _ in sorted_ids[:top_k]]
    print(f"[rrf] fused to {len(ids)} ids")
    return ids

# ---- min-new-words dedupe ----
_word_re = re.compile(r"\w+")
_DEFAULT_STOPWORDS = {"the","is","in","and","to","a","of","it","for","i","you","we","they","that","this","with","on","was","are","but","be","as","have","has","had","not","or","if","so","an","at","from","by","your","my","me"}

def _token_set(text: str, stopwords=None):
    toks = _word_re.findall((text or "").lower())
    if stopwords:
        return {t for t in toks if t not in stopwords}
    return set(toks)

def dedupe_by_min_new_words(candidates: List[Dict], min_new_words: int = MIN_NEW_WORDS, stopwords=None, max_keep=None) -> List[Dict]:
    if stopwords is None:
        stopwords = _DEFAULT_STOPWORDS
    if not candidates:
        return []
    selected = []
    union = set()
    for c in candidates:
        toks = _token_set(c.get("text",""), stopwords)
        new = toks - union
        if len(new) >= min_new_words:
            selected.append(c)
            union.update(toks)
            if max_keep and len(selected) >= max_keep:
                break
    print(f"[dedupe] kept {len(selected)}/{len(candidates)} candidates after min-new-words")
    return selected

# ---- MMR ----
def mmr_select(query_emb, candidate_embs, candidate_indices, top_k, lambda_param=MMR_LAMBDA):
    if not candidate_embs:
        return []
    import numpy as np
    C = np.vstack([np.array(e) for e in candidate_embs]).astype(np.float32)
    Q = np.array(query_emb).astype(np.float32)
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
    Qn = Q / (np.linalg.norm(Q) + 1e-12)
    sim_q = (Cn @ Qn).reshape(-1)
    N = Cn.shape[0]
    selected_local = []
    remaining = list(range(N))
    if lambda_param == 0.0:
        sim_matrix = Cn @ Cn.T
        sim_matrix = sim_matrix - np.eye(N) * 1e9
        first_local = int(np.argmin(np.max(sim_matrix, axis=1)))
    else:
        first_local = int(np.argmax(sim_q))
    selected_local.append(first_local)
    if first_local in remaining:
        remaining.remove(first_local)
    while len(selected_local) < min(top_k, N) and remaining:
        best_score = None; best_idx = None
        for idx in remaining:
            rel = float(sim_q[idx])
            sims_to_sel = (Cn[idx:idx+1] @ Cn[selected_local].T).reshape(-1)
            red = float(np.max(sims_to_sel)) if sims_to_sel.size > 0 else 0.0
            score = lambda_param * rel - (1.0 - lambda_param) * red
            if best_score is None or score > best_score:
                best_score = score; best_idx = idx
        if best_idx is None:
            break
        selected_local.append(best_idx)
        remaining.remove(best_idx)
    return [candidate_indices[i] for i in selected_local]

# ---- prompt & chat call ----
def build_prompt(chunks: List[Dict], question: str, memory = None, max_context_chars=MAX_CONTEXT_CHARS) -> Tuple[str,str]:
    parts = []
    for c in chunks:
        txt = c.get("text") or ""
        parts.append(f"[{c.get('id')}] {txt[:800] + ('...[truncated]' if len(txt) > 800 else '')}")
    context = "\n\n---\n\n".join(parts)
    if len(context) > max_context_chars:
        context = context[-max_context_chars:]
    system = ("You are an assistant. Answer ONLY using the provided context snippets. Do NOT hallucinate. "
              "If answer not present, respond: I don't know. Cite snippet ids in square brackets.")
    user = f"Context:\n{context}\n\nQuestion:\n{question}\n\n Memory (information of previous queries and answer) \n {memory} \nAnswer concisely and include snippet id citations inline."
    return system, user

def call_chat(system: str, user: str, model: str = LLM_MODEL, max_tokens: int = 300) -> str:
    init()
    if _openai_client is None:
        return "OPENAI_API_KEY not set — cannot call LLM."
    try:
        resp = _openai_client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":system}, {"role":"user","content":user}],
            temperature=0.0,
            max_tokens=max_tokens
        )
    except Exception as e:
        return f"OpenAI call failed: {e}"
    try:
        return resp.choices[0].message.content.strip()
    except Exception:
        try:
            return resp["choices"][0]["message"]["content"].strip()
        except Exception:
            return str(resp)

# ---- high-level pipeline ----
def hybrid_retrieve_and_answer(question: str, memory = None, domain_filter: dict = None) -> Dict:
    print(f"[pipeline] question: {question}")
    # ensure init done (text field selected, clients ready)
    init()
    bm25_ids = []
    try:
        bm25_ids = bm25_search(question, top_k=TOP_K_SPARSE)
    except Exception as e:
        print("[pipeline] bm25_search failed:", e)
    q_emb = embed_query(question)
    dense_ids = dense_search(q_emb, top_k=TOP_K_DENSE, where=domain_filter)
    fused_ids = rrf_combine([bm25_ids, dense_ids], k_rrf=RRK, top_k=FINAL_K)
    if not fused_ids:
        return {"answer": "I don't know (no fused candidates)", "citations": [], "snippets": []}
    candidates, _ = fetch_docs_and_embs(fused_ids)
    if not candidates:
        return {"answer": "I don't know (no candidate docs)", "citations": [], "snippets": []}
    candidates_filtered = dedupe_by_min_new_words(candidates, min_new_words=MIN_NEW_WORDS)
    if not candidates_filtered:
        candidates_filtered = candidates
    ids_post = [c["id"] for c in candidates_filtered]
    cand_embs_post = []
    if ids_post:
        try:
            get_out = _collection.get(ids=ids_post, include=["embeddings"])
            emb_raw = get_out.get("embeddings")
            if emb_raw is None:
                emb_list = []
            elif isinstance(emb_raw, list) and len(emb_raw) and isinstance(emb_raw[0], list):
                emb_list = emb_raw[0]
            elif isinstance(emb_raw, list):
                emb_list = emb_raw
            else:
                emb_list = []
            if emb_list and len(emb_list) == len(ids_post):
                import numpy as np
                cand_embs_post = [np.array(e) for e in emb_list]
            else:
                cand_embs_post = []
        except Exception as e:
            print("[hybrid] failed to re-fetch embeddings:", e)
            cand_embs_post = []
    if cand_embs_post:
        candidate_indices = list(range(len(cand_embs_post)))
        selected_indices = mmr_select(q_emb, cand_embs_post, candidate_indices, top_k=MMR_TOP_K, lambda_param=MMR_LAMBDA)
        selected_chunks = [candidates_filtered[i] for i in selected_indices]
    else:
        selected_chunks = candidates_filtered[:MMR_TOP_K]
    seen = set(); final_chunks = []
    for c in selected_chunks:
        if c["id"] in seen: continue
        seen.add(c["id"]); final_chunks.append(c)
        if len(final_chunks) >= MMR_TOP_K: break
    system, user = build_prompt(final_chunks, question, memory=memory)
    answer = call_chat(system, user)
    cited = re.findall(r"\[([0-9a-fA-F\-]{8,64})\]", answer)
    if not cited:
        cited = [c["id"] for c in final_chunks]
    return {"answer": answer, "citations": cited, "snippets": final_chunks}

# ==========================================================
# Public API
# ==========================================================
def answer_query(query: str, memory = None, domain: Optional[str] = None) -> Dict:
    """
    Importable wrapper to answer a query. Lazily initializes clients if needed.
    Example:
        from query_local_hybrid_fixed import answer_query
        res = answer_query("What is refund policy?", domain="ecommerce")
    """
    domain_filter = {"domain": domain} if domain else None
    return hybrid_retrieve_and_answer(query, memory=memory, domain_filter=domain_filter)

# ==========================================================
# ---- REPL ----
# ==========================================================
def repl():
    print("Local Hybrid RAG REPL (fixed). Type 'quit' to exit.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break
        if not q:
            continue
        if q.lower() in ("quit","exit"):
            break
        dom = input("Optional domain (press enter to skip): ").strip()
        mf = {"domain": dom} if dom else None
        t0 = time.time()
        out = hybrid_retrieve_and_answer(q, memory = "no information", domain_filter=mf)
        dt = time.time() - t0
        print(f"\n(Elapsed {dt:.2f}s)\n=== ANSWER ===\n{out['answer']}\n")
        print("=== CITATIONS ===")
        for c in out["citations"]:
            print(f"[{c}]")
        print("\n=== SNIPPETS ===")
        for s in out["snippets"]:
            print(f"id={s.get('id')} dist={s.get('distance')}\n{s.get('text')[:400]}...\n---")
    print("Exited REPL.")

if __name__ == "__main__":
    repl()
