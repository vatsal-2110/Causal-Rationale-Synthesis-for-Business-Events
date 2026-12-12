import torch
import csv
import json
from sentence_transformers import SentenceTransformer
import math
from typing import List, Dict, Optional
import numpy as np
from tqdm import tqdm
import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
import torch

CSV_PATH = "/content/short.csv"   # your CSV
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "bge_chunks"
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 64                   # adjust down if you get OOM
NORMALIZE = True                  # keep embeddings normalized for cosine-like search
# ----------------------------------------

# --- load model on GPU (if available) ---
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print("Loading model on", device)
# model = SentenceTransformer(EMBED_MODEL, device=device)

def safe_load_json(s):
    if s is None:
        return {}
    s = s.strip()
    if s == "" or s.lower() == "nan":
        return {}
    return json.loads(s)

def extract_id_to_turnidx_with_text(data, labels_obj):
    spans_out = {}
    spans_text_out = {}
    flows_out = {}
    flows_text_out = {}

    # ---- helper: convert turn_idx → actual turn text ----
    def resolve_text(idx):
        idx_str = str(idx)

        # case 1: labels is a dict
        if isinstance(labels_obj, dict):
            if idx_str in labels_obj:
                val = labels_obj[idx_str]
                if isinstance(val, dict):
                    return (val.get("turn") or val.get("turn_text") or val.get("text") or "").strip()
                return str(val).strip()

        # case 2: labels is a list of dicts
        if isinstance(labels_obj, list):
            for item in labels_obj:
                if not isinstance(item, dict):
                    continue
                if str(item.get("turn_idx")) == idx_str:
                    return (item.get("turn") or item.get("turn_text") or item.get("text") or "").strip()

            # fallback: maybe list is just ["line1", "line2"]
            try:
                idx_int = int(idx)
                if 0 <= idx_int < len(labels_obj):
                    entry = labels_obj[idx_int]
                    if isinstance(entry, dict):
                        return (entry.get("turn") or entry.get("turn_text") or "").strip()
                    return str(entry).strip()
            except:
                pass

        return ""

    # ============================
    #          SPANS
    # ============================
    for item in data.get("spans", []):
        # Format A: {"id": "...", "turn_idx": [...]}
        if isinstance(item, dict) and "id" in item:
            sid = item["id"]
            turn_idxs = list(item.get("turn_idx", []))
            spans_out[sid] = turn_idxs
            spans_text_out[sid] = [resolve_text(t) for t in turn_idxs]
            continue

        # Format B: {"<id>": {"turn_idx": [...]} }
        if isinstance(item, dict) and len(item) == 1:
            sid = list(item.keys())[0]
            inner = item[sid] or {}
            turn_idxs = list(inner.get("turn_idx", []))
            spans_out[sid] = turn_idxs
            spans_text_out[sid] = [resolve_text(t) for t in turn_idxs]
            continue

    # ============================
    #          FLOWS
    # ============================
    for item in data.get("flows", []):
        # Format A/B: {"FlowName": {"id": "...", "turn_idx": [...]}}
        if isinstance(item, dict) and len(item) == 1:
            flow_name = list(item.keys())[0]
            inner = item[flow_name] or {}

            fid = inner.get("id", flow_name)   # prefer id if present
            turn_idxs = list(inner.get("turn_idx", []))

            flows_out[fid] = turn_idxs
            flows_text_out[fid] = [resolve_text(t) for t in turn_idxs]
            continue

        # Format C (rare): {"id": "...", "turn_idx": [...]}
        if isinstance(item, dict) and "id" in item:
            fid = item["id"]
            turn_idxs = list(item.get("turn_idx", []))
            flows_out[fid] = turn_idxs
            flows_text_out[fid] = [resolve_text(t) for t in turn_idxs]
            continue

    return spans_text_out, flows_text_out

def join_text_lists(data, key_name="spans"):
    output = {key_name: []}

    for block in data.get(key_name, []):
        new_block = {}
        for sid, text_list in block.items():

            # join with ". "
            joined = ". ".join(s.strip().rstrip('.') for s in text_list)

            # ensure final period
            if not joined.endswith("."):
                joined += "."

            new_block[sid] = joined

        output[key_name].append(new_block)

    return output

# ---------- utility functions ----------
def normalize_embeddings(embs: np.ndarray) -> np.ndarray:
    """L2-normalize rows of embeddings (in-place safe)."""
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    # avoid division by zero
    norms[norms == 0.0] = 1.0
    return embs / norms

def batch_iter(iterable, batch_size):
    """Yield successive batches from iterable."""
    for i in range(0, len(iterable), batch_size):
        yield iterable[i:i + batch_size]

# ---------- main function ----------
def upsert_chunks_to_chroma(
    chunks: List[Dict],
    model,
    collection_name: str = "chunks_collection",
    persist_directory: Optional[str] = "./chroma_db",
    batch_size: int = 64,
    normalize: bool = True,
    metadata_keys: Optional[List[str]] = None,
):
    
    # validate
    if not chunks:
        raise ValueError("`chunks` is empty")

    # init chroma client with persistent DB    
    client = chromadb.PersistentClient(
    path="/content/chromadb",
    settings=Settings(),
    tenant=DEFAULT_TENANT,
    database=DEFAULT_DATABASE)


    collection = client.get_or_create_collection(name=collection_name)

    # prepare lists
    ids = []
    texts = []
    metadatas = []

    for c in chunks:
        if "id" not in c or "text" not in c:
            raise ValueError("Each chunk must have 'id' and 'text' keys")
        ids.append(c["id"])
        texts.append(c["text"])
        if metadata_keys:
            md = {k: c.get(k) for k in metadata_keys}
        else:
            md = {}
        metadatas.append(md)

    # compute embeddings in batches to avoid OOM
    embeddings = []
    n_batches = math.ceil(len(texts) / batch_size)
    for batch in tqdm(list(batch_iter(texts, batch_size)), desc="Embedding batches", total=n_batches):
        # model.encode returns numpy array by default for sentence-transformers
        # set show_progress_bar=False to avoid nested tqdm
        emb_batch = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        if normalize:
            emb_batch = normalize_embeddings(emb_batch)
        embeddings.append(emb_batch)

    embeddings = np.vstack(embeddings)
    assert embeddings.shape[0] == len(texts), "embedding count mismatch"

    # Upsert in batches to Chroma (helps large datasets)
    for i in tqdm(range(0, len(ids), batch_size), desc="Upserting into Chroma"):
        j = min(i + batch_size, len(ids))
        sub_ids = ids[i:j]
        sub_texts = texts[i:j]
        sub_embeddings = embeddings[i:j].tolist() 
        # print(sub_embeddings)  # chroma accepts list of lists
        sub_mds = metadatas[i:j] if any(metadatas) else None

        # upsert: you can pass embeddings directly
        collection.upsert(
            ids=sub_ids,
            documents=sub_texts,
            embeddings=sub_embeddings,
            metadatas=sub_mds
        )

    # persist (Chroma auto-persistes depending on settings; explicit persist call if available)
    try:
        client.persist()
    except Exception:
        # some chroma versions may not have persist() or auto-persist; ignore if not supported
        pass

    return collection




with open(CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    transcripts_list = list(reader)
print("Rows loaded:", len(transcripts_list))

doc = {
    "spans":[],
    "flows":[]
}
for row_idx, row in enumerate(transcripts_list):
    print(f"Processing transcript row {row_idx}...")

    # ---- these two fields MUST exist in your CSV ----
    labels_str = row["labels"]
    analysis_str = row["analysis"]
    span_flow_str = row["span_flow_metadata"]

    # parse JSON
    labels = safe_load_json(labels_str)
    analysis = safe_load_json(analysis_str)
    span_flow_metadata = safe_load_json(span_flow_str)

    spans_text_out, flows_text_out = extract_id_to_turnidx_with_text(span_flow_metadata, labels)
    doc["spans"].append(spans_text_out)
    doc["flows"].append(flows_text_out)

joined_spans = join_text_lists(doc, key_name="spans")
joined_flows = join_text_lists(doc, key_name="flows")
spans_final = []
for i in joined_spans['spans']:
  for j in i:
    spans_final.append({"id":j,"text":i[j]})
flows_final = []
for i in joined_flows['flows']:
  for j in i:
    flows_final.append({"id":j,"text":i[j]})
chunks = spans_final + flows_final

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 64
NORMALIZE = True

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Loading model on", device)
model = SentenceTransformer(EMBED_MODEL, device=device)

    # Example chunks list (you can replace with your actual data)


    # call the upsert function
collection = upsert_chunks_to_chroma(
        chunks,
        model,
        collection_name="support_dialogs",
        persist_directory="./chroma_persist",
        batch_size=BATCH_SIZE,
        normalize=NORMALIZE,
        metadata_keys=["other_meta"]
)

print("       Done. Collection name:", collection.name)