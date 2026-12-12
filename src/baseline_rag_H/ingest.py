import os, json, shutil, math, time
from pathlib import Path
from typing import List
import numpy as np
import torch
import faiss
from transformers import AutoTokenizer, AutoModel
from whoosh import index, fields
from whoosh.qparser import MultifieldParser, OrGroup

# Paths
DATA_PATH = "data/sample_newdataset.json"
OUT_DIR = Path("rag_index")
WHOOSH_DIR = OUT_DIR / "whoosh_index"
FAISS_DIR = OUT_DIR / "faiss"
MAPPING_PATH = OUT_DIR / "span_mapping.json"
SPAN_ORDER_PATH = OUT_DIR / "span_order.json"
EMB_NPY = FAISS_DIR / "embeddings.npy"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FAISS_DIR.mkdir(parents=True, exist_ok=True)

# Embedding model
HF_MODEL = "BAAI/bge-large-en-v1.5"   # as requested
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK_TURNS = 2  # pair agent+customer (adjust if you want)

# 1) load data
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)
print(f"Loaded {len(data)} transcripts from {DATA_PATH}.")

# 2) chunk into spans
def normalize_text(t: str) -> str:
    return t.replace("\n"," ").strip()

spans = []
for doc in data:
    tid = doc.get("transcript_id")
    conv = doc.get("conversation", [])
    turns = [f'{t["speaker"]}: {normalize_text(t["text"])}' for t in conv]
    i = 0
    while i < len(turns):
        chunk = turns[i:i+CHUNK_TURNS]
        text = " ".join(chunk)
        span_id = f"span_id_{len(spans)+1}"
        meta = {
            "transcript_id": tid,
            "domain": doc.get("domain"),
            "intent": doc.get("intent"),
            "time_of_interaction": doc.get("time_of_interaction"),
            "reason_for_call": doc.get("reason_for_call")
        }
        spans.append({"span_id": span_id, "text": text, "meta": meta})
        i += CHUNK_TURNS

print(f"Created {len(spans)} spans (chunk size {CHUNK_TURNS}).")

# 3) Build Whoosh index (store time as TEXT to avoid parse issues)
if WHOOSH_DIR.exists():
    shutil.rmtree(WHOOSH_DIR)
WHOOSH_DIR.mkdir(parents=True, exist_ok=True)

schema = fields.Schema(
    span_id=fields.ID(stored=True, unique=True),
    text=fields.TEXT(stored=True),
    domain=fields.KEYWORD(stored=True, commas=True, lowercase=True),
    intent=fields.KEYWORD(stored=True, commas=True, lowercase=True),
    time_of_interaction=fields.TEXT(stored=True),   # store as TEXT to avoid datetime parse errors
    transcript_id=fields.ID(stored=True)
)

ix = index.create_in(str(WHOOSH_DIR), schema)
writer = ix.writer(limitmb=512)
for s in spans:
    writer.add_document(
        span_id=s["span_id"],
        text=s["text"],
        domain=s["meta"].get("domain","") or "",
        intent=s["meta"].get("intent","") or "",
        time_of_interaction=str(s["meta"].get("time_of_interaction","") or ""),
        transcript_id=s["meta"].get("transcript_id","") or ""
    )
writer.commit()
print("Whoosh BM25 index built.")

# 4) Build dense embeddings with BGE (HuggingFace transformers)
print(f"Loading HF model {HF_MODEL} on {DEVICE} ...")
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(HF_MODEL, trust_remote_code=True).to(DEVICE)
model.eval()

def embed_texts(texts: List[str], batch_size=8):
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
            out = model(**encoded)
            # BGE-style: use last_hidden_state and mean pooling with attention mask
            token_embeddings = out.last_hidden_state  # (B, L, D)
            attention_mask = encoded["attention_mask"].unsqueeze(-1)  # (B,L,1)
            summed = (token_embeddings * attention_mask).sum(1)
            counts = attention_mask.sum(1).clamp(min=1e-9)
            emb = summed / counts  # (B, D)
            emb = emb.cpu().numpy()
            all_embs.append(emb)
    return np.vstack(all_embs)

texts = [s["text"] for s in spans]
print("Computing embeddings (this may take a while)...")
embeddings = embed_texts(texts, batch_size=8)
print("Embeddings shape:", embeddings.shape)

# Normalize and save embeddings
faiss.normalize_L2(embeddings)
np.save(str(EMB_NPY), embeddings)

# Build FAISS index (IndexFlatIP works with normalized vectors; IP ~ cosine)
d = embeddings.shape[1]
index_faiss = faiss.IndexFlatIP(d)
index_faiss.add(embeddings)
faiss.write_index(index_faiss, str(FAISS_DIR / "faiss_index.idx"))
print("FAISS index built and saved.")

# 5) Save span mapping and order (so we can map index positions -> span_ids)
span_map = { s["span_id"]: {"text": s["text"], "meta": s["meta"]} for s in spans }
with open(MAPPING_PATH, "w", encoding="utf-8") as f:
    json.dump(span_map, f, indent=2)

span_order = [s["span_id"] for s in spans]
with open(SPAN_ORDER_PATH, "w", encoding="utf-8") as f:
    json.dump(span_order, f, indent=2)

print("Saved span mapping and span order.")
print("Ingest completed. Index files in /mnt/data/rag_index/")
