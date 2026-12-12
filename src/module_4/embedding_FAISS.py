import os
import json
import math
from typing import Dict, Optional, Tuple
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss
# For upsert uncomment the following lines
# from config import *
# CSV_PATH = DEFAULT_CSV_FILE # your CSV

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 64
NORMALIZE = True     

def safe_load_json(s):
    if not isinstance(s, str):
        return {}
    s = s.strip()
    if s == "" or s.lower() == "nan":
        return {}
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {}

def extract_id_to_turnidx_with_text(data, labels_obj):
    spans_out = {}
    spans_text_out = {}
    flows_out = {}
    flows_text_out = {}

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

    # Spans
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

    # Flows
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
            joined = ". ".join(s.strip().rstrip('.') for s in text_list)
            if not joined.endswith("."):
                joined += "."
            new_block[sid] = joined

        output[key_name].append(new_block)

    return output

def extract_chunks_from_csv(csv_path: str, verbose: bool = True) -> Dict[str, str]:
    """
    Reads the CSV containing labels, analysis, and span_flow_metadata,
    extracts span/flow texts, joins them, and returns:

        { chunk_id : chunk_text }

    This function encapsulates exactly the logic you wrote earlier.
    """
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        transcripts_list = list(reader)

    if verbose:
        print("Rows loaded:", len(transcripts_list))

    doc = { "spans": [], "flows": [] }

    for row_idx, row in enumerate(transcripts_list):
        if verbose and row_idx % 1000 == 0:
            print(f"Processing transcript row {row_idx}...")

        labels = safe_load_json(row.get("labels", ""))
        span_flow_metadata = safe_load_json(row.get("span_flow_metadata", ""))

        spans_text_out, flows_text_out = extract_id_to_turnidx_with_text(
            span_flow_metadata, labels
        )

        doc["spans"].append(spans_text_out)
        doc["flows"].append(flows_text_out)

    joined_spans = join_text_lists(doc, key_name="spans")
    joined_flows = join_text_lists(doc, key_name="flows")

    spans_final = []
    for span_dict in joined_spans["spans"]:
        for chunk_id, text in span_dict.items():
            spans_final.append({"id": chunk_id, "text": text})

    flows_final = []
    for flow_dict in joined_flows["flows"]:
        for chunk_id, text in flow_dict.items():
            flows_final.append({"id": chunk_id, "text": text})

    chunks = spans_final + flows_final
    id_to_text = {item["id"]: item["text"] for item in chunks}

    if verbose:
        print(f"Extracted {len(id_to_text)} chunks.")

    return id_to_text

## Helpers
def normalize_embeddings(embs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return embs / norms

def batch_iter(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]

## Core functions
def create_or_load_index(persist_dir: str = "./faiss_persist", index_filename: str = "faiss.index"):
    """
    Returns: (index or None if missing, id_map (dict str(int)->orig_id) or {}, texts dict, meta_info dict)
    """
    os.makedirs(persist_dir, exist_ok=True)
    idx_path = os.path.join(persist_dir, index_filename)
    if not os.path.exists(idx_path):
        return None, {}, {}, {"next_id": 1}
    index = faiss.read_index(idx_path)
    with open(os.path.join(persist_dir, "id_map.json"), "r", encoding="utf-8") as f:
        id_map = json.load(f)
    with open(os.path.join(persist_dir, "texts.json"), "r", encoding="utf-8") as f:
        texts = json.load(f)
    with open(os.path.join(persist_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, id_map, texts, meta

def load_faiss(persist_dir="data/faiss-chunk-embed/faiss_persist", index_filename="faiss.index"):
    idx_path = os.path.join(persist_dir, index_filename)
    index = faiss.read_index(idx_path)

    with open(os.path.join(persist_dir, "id_map.json"), "r", encoding="utf-8") as f:
        id_map = json.load(f)

    with open(os.path.join(persist_dir, "texts.json"), "r", encoding="utf-8") as f:
        texts = json.load(f)

    with open(os.path.join(persist_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    return index, id_map, texts, meta

def save_index_and_meta(index, id_map: Dict[str,str], texts: Dict[str,str], persist_dir: str = "./faiss_persist", index_filename: str = "faiss.index"):
    os.makedirs(persist_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(persist_dir, index_filename))
    with open(os.path.join(persist_dir, "id_map.json"), "w", encoding="utf-8") as f:
        json.dump(id_map, f, ensure_ascii=False)
    with open(os.path.join(persist_dir, "texts.json"), "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)

def upsert_dict_to_faiss(
    id_to_text: Dict[str, str],
    model: SentenceTransformer,
    persist_dir: str = "./faiss_persist",
    index_filename: str = "faiss.index",
    batch_size: int = 64,
    normalize: bool = True
) -> Tuple[faiss.Index, Dict[str,str], Dict[str,str], dict]:
    """
    Upsert (create or add) embeddings for id->text dict into FAISS.
    Returns: (index, id_map, texts, meta)
      - id_map: { "<int_id>": "<original_string_id>" }
      - texts: { "<orig_id>": "<text>" }
      - meta: {"next_id": <int>}
    """

    index, id_map, texts, meta = create_or_load_index(persist_dir, index_filename)
    next_id = int(meta.get("next_id", 1))

    new_ids = []
    new_texts = []
    for orig_id, txt in id_to_text.items():
        orig_id = str(orig_id)
        if orig_id in texts:
            continue
        new_ids.append(orig_id)
        new_texts.append(txt)

    if not new_ids:
        print("No new items to add.")
        return index, id_map, texts, meta

    emb_batches = []
    n_batches = math.ceil(len(new_texts) / batch_size)
    for batch in tqdm(list(batch_iter(new_texts, batch_size)), desc="Embedding batches", total=n_batches):
        emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        if normalize:
            emb = normalize_embeddings(emb)
        emb_batches.append(np.asarray(emb, dtype=np.float32))
    new_embeddings = np.vstack(emb_batches)

    dim = new_embeddings.shape[1]
    if index is None:
        index_flat = faiss.IndexFlatIP(dim)
        index = faiss.IndexIDMap(index_flat)
    else:
        if index.d != dim:
            raise ValueError(f"Dimension mismatch: existing index dim={index.d}, new embeddings dim={dim}")

    count_new = len(new_ids)
    new_int_ids = np.arange(next_id, next_id + count_new, dtype=np.int64)
    index.add_with_ids(new_embeddings, new_int_ids)

    # update maps and texts
    for i, orig_id in enumerate(new_ids):
        id_map[str(int(new_int_ids[i]))] = orig_id
        texts[orig_id] = new_texts[i]

    # update meta next_id
    meta = {"next_id": int(new_int_ids[-1]) + 1}

    save_index_and_meta(index, id_map, texts, persist_dir, index_filename)
    with open(os.path.join(persist_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print(f"Added {count_new} items. Next id: {meta['next_id']}")
    return index, id_map, texts, meta

def search_faiss_by_query(
    query: str,
    model: SentenceTransformer,
    index: faiss.Index,
    id_map: Dict[str,str],
    texts: Dict[str,str],
    top_k: int = 5,
    normalize: bool = True
):
    q_emb = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    if normalize:
        q_emb = normalize_embeddings(q_emb)
    q_emb = np.asarray(q_emb, dtype=np.float32)
    distances, int_ids = index.search(q_emb, top_k)
    distances = distances[0]
    int_ids = int_ids[0]
    out = []
    for score, iid in zip(distances, int_ids):
        if iid == -1:
            continue
        orig_id = id_map.get(str(int(iid)))
        out.append({
            "orig_id": orig_id,
            "score": float(score),
            "text": texts.get(orig_id)
        })
    return out


if __name__ == "__main__":
    # Load model (use GPU if available)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

    # Upsert into FAISS
    # id_to_text = extract_chunks_from_csv(CSV_PATH, verbose=True)
    # index, id_map, texts, meta = upsert_dict_to_faiss(id_to_text, model, persist_dir="/kaggle/working/faiss_persist", batch_size=64)
    
    # Search
    index, id_map, texts, meta = load_faiss("data/faiss-chunk-embed/faiss_persist", "faiss.index")
    results = search_faiss_by_query("why are my customers unhappy with our delivery experience? give reasons", model, index, id_map, texts, top_k=2)
    print(results)