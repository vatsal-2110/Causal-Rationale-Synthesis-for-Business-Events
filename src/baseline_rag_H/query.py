import os, json, numpy as np, faiss, pprint, time
from whoosh import index
from whoosh.qparser import MultifieldParser, OrGroup
from transformers import AutoTokenizer, AutoModel
import torch

# -------- CONFIG --------
OUT_DIR = "data/db_baseline_2"
WHOOSH_DIR = OUT_DIR + "/whoosh_index"
FAISS_DIR = OUT_DIR + "/faiss"
MAPPING_PATH = OUT_DIR + "/span_mapping.json"
SPAN_ORDER_PATH = OUT_DIR + "/span_order.json"
EMB_NPY = FAISS_DIR + "/embeddings.npy"
HF_MODEL = "BAAI/bge-large-en-v1.5"   # same model used for ingest
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------- LOAD SAVED ARTIFACTS --------
if not os.path.exists(MAPPING_PATH):
    raise FileNotFoundError(f"Span mapping not found at {MAPPING_PATH}. Run ingest cell first.")

with open(MAPPING_PATH, "r", encoding="utf-8") as f:
    span_map = json.load(f)
with open(SPAN_ORDER_PATH, "r", encoding="utf-8") as f:
    span_order = json.load(f)

# Whoosh index
if not os.path.exists(WHOOSH_DIR):
    raise FileNotFoundError(f"Whoosh index not found at {WHOOSH_DIR}. Run ingest cell first.")
ix = index.open_dir(WHOOSH_DIR)
searcher = ix.searcher()
parser = MultifieldParser(["text","intent","domain"], schema=ix.schema, group=OrGroup)

# FAISS index and embeddings
if not os.path.exists(FAISS_DIR + "/faiss_index.idx"):
    raise FileNotFoundError(f"FAISS index not found at {FAISS_DIR}. Run ingest cell first.")
index_faiss = faiss.read_index(FAISS_DIR + "/faiss_index.idx")
embeddings = np.load(EMB_NPY)

# HF tokenizer+model to embed queries (use same model used during ingest)
print(f"Loading tokenizer+model {HF_MODEL} on {DEVICE} ... (this may take a while)")
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(HF_MODEL, trust_remote_code=True).to(DEVICE)
model.eval()

def embed_query(query: str):
    """Return normalized embedding (Faiss-ready) for a single query string."""
    with torch.no_grad():
        encoded = tokenizer([query], padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        out = model(**encoded)
        token_embeddings = out.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1)
        summed = (token_embeddings * attention_mask).sum(1)
        counts = attention_mask.sum(1).clamp(min=1e-9)
        emb = (summed / counts).cpu().numpy()
    faiss.normalize_L2(emb)
    return emb

# -------- RETRIEVAL FUNCTIONS --------
def bm25_search(query, top_k=50):
    """Return list of (span_id, score) from Whoosh BM25."""
    q = parser.parse(query)
    results = searcher.search(q, limit=top_k)
    hits = [(r["span_id"], float(r.score)) for r in results]
    return hits

def dense_search(query, top_k=50):
    """Return list of (span_id, score) from FAISS (cosine similarity via normalized vectors)."""
    q_emb = embed_query(query)
    D, I = index_faiss.search(q_emb, top_k)
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        sid = span_order[int(idx)]
        hits.append((sid, float(score)))
    return hits

def rrf_combine(sparse_hits, dense_hits, k_rrf=60, top_k=10):
    """Reciprocal Rank Fusion (RRF) combining two ranked lists."""
    scores = {}
    for rank, (sid, _) in enumerate(sparse_hits, start=1):
        scores[sid] = scores.get(sid, 0.0) + 1.0/(k_rrf + rank)
    for rank, (sid, _) in enumerate(dense_hits, start=1):
        scores[sid] = scores.get(sid, 0.0) + 1.0/(k_rrf + rank)
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return [sid for sid, _ in ranked]

# -------- ANSWER GENERATION (OpenAI new client + robust parsing) --------
def generate_answer_with_spans(query, top_spans, memory=None):
    """
    Use OpenAI new client (OpenAI(...).chat.completions.create(...)) to generate a JSON answer.
    If OPENAI_API_KEY not present, returns an extractive JSON fallback.
    """
    spans_text = ""
    for sid in top_spans:
        spans_text += f"\n=== {sid} ===\n{span_map[sid]['text']}\n"
    
    from dotenv import load_dotenv
    load_dotenv()
    openai_key = os.getenv("OPENAI_API_KEY")

    if not openai_key:
        # Fallback - return concatenated spans as simple JSON (no LLM call)
        import json
        answer = " ".join([span_map[sid]["text"] for sid in top_spans[:5]])
        return json.dumps({"answer": answer[:1500], "source_spans": top_spans}, ensure_ascii=False)

    # Try to use modern OpenAI client
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("Please install openai>=1.0.0 (`pip install openai`) to use OpenAI client.") from e

    client = OpenAI(api_key=openai_key)

    prompt = f"""
You are a helpful assistant. Use ONLY the text in the spans below to answer the question.
Do NOT invent facts. Return a JSON object with keys:
 - "answer": a concise answer (1-4 sentences),
 - "source_spans": an ordered list of span IDs supporting the answer.

Question: {query}

Memory (information of past query and answer)
{memory}
Spans:
{spans_text}

Return valid JSON only.
"""

    # Call chat completions via new client
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",   # change if you want another supported model
            messages=[
                {"role": "system", "content": "You must answer ONLY from provided spans and provide JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=512
        )

    except Exception as e:
        # surface helpful debugging info
        raise RuntimeError(f"OpenAI API call failed: {e}")

    # Robust extraction of assistant content from resp
    try:
        # preferred: resp.choices[0].message.content
        content = resp.choices[0].message.content
        if isinstance(content, str):
            return content.strip()
        # If it's an object with .content property returning list/dict, stringify
        return str(content).strip()
    except Exception:
        # fallback attempts for various client/library shapes
        try:
            # older style: resp.choices[0].message["content"]
            content = resp.choices[0].message["content"]
            return content.strip() if isinstance(content, str) else str(content).strip()
        except Exception:
            try:
                # even older style: resp.choices[0].text
                content = resp.choices[0].text
                return content.strip()
            except Exception:
                # Debug: print resp structure for inspection
                print("Unable to parse OpenAI response. Dumping object for debug:")
                pprint.pprint(resp)
                raise RuntimeError("Could not parse assistant content from OpenAI response. Inspect printed resp.")

# -------- FULL HYBRID PIPELINE --------
def hybrid_answer(query, memory=None, bm25_k=50, dense_k=50, final_k=10):
    sparse = bm25_search(query, top_k=bm25_k)
    dense = dense_search(query, top_k=dense_k)
    top_spans = rrf_combine(sparse, dense, k_rrf=60, top_k=final_k)
    answer_json = generate_answer_with_spans(query, top_spans, memory = memory)
    return {"query": query, "citations": top_spans, "answer": answer_json}

def answer_query(query, memory=None):
    return hybrid_answer(query, memory=memory)

# -------- EXAMPLE / TEST RUN --------
if __name__ == "__main__":
    # Example query (replace with any query)
    q = "why are customers are not happy?"
    start = time.time()
    out = hybrid_answer(q, memory="no information")
    elapsed = time.time() - start
    print(f"Elapsed: {elapsed:.2f}s")
    print("Answer/JSON:\n", out["answer"])
    print("Citation")
    print(out["citations"])