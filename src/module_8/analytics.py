import csv 
import json
import sys
import argparse
from typing import Any
from sentence_transformers import SentenceTransformer
import torch
import matplotlib.pyplot as plt

def get_device(device_preference: str = None) -> str:
    """
    Get the appropriate device (cuda or cpu) based on availability.
    If device_preference is provided and available, use it; otherwise auto-detect.
    """
    if device_preference:
        if device_preference.lower() == "cuda":
            try:
                if torch.cuda.is_available():
                    return "cuda"
                else:
                    print("[Device Check] CUDA requested but not available, falling back to CPU")
                    return "cpu"
            except Exception as e:
                print(f"[Device Check] Error checking CUDA: {e}. Using CPU")
                return "cpu"
        return device_preference.lower()
    
    # Auto-detect
    try:
        if torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    except Exception:
        return "cpu"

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

def calculate_cat_vec_percent(csv_path: str, filterlist: list, retrievedlist: list) -> list:
    """
    Calculate category vector percentages.
    
    Logic: (sum_n(k_i . n_j))/sum_k(sum_n(k_i . n_j)) -> percentage
    n is the spans which come after filtering, k is the spans that come after retrieval and reranking
    
    Args:
        csv_path: Path to CSV file containing label_specific_span_flow_metadata column
        filterlist: List of IDs that passed filtering
        retrievedlist: List of IDs that passed retrieval and reranking
    
    Returns:
        List of category vector percentages
    """
    span_id_to_cv = []
    flow_id_to_cv = []
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        transcripts_list = list(reader)
    # print("Rows loaded:", len(transcripts_list))
    
    for row_idx, row in enumerate(transcripts_list):
        
        span_flow_str = row["label_specific_span_flow_metadata"]
        
        # parse JSON
        label_specific_span_flow_metadata = safe_load_json(span_flow_str)
        spans = label_specific_span_flow_metadata.get("spans", [])
        for item in spans:
            if isinstance(item, dict) and "id" in item and "category_vector" in item:
                span_id_to_cv.append({item["id"]: item["category_vector"]})
        flows = label_specific_span_flow_metadata.get("flows", [])
        for item in flows:
            if not isinstance(item, dict):
                continue
            for val in item.values():
                if isinstance(val, dict) and "id" in val and "category_vector" in val:
                    flow_id_to_cv.append({val["id"]: val["category_vector"]})
                        
    # Build lookup dictionaries
    span_cv_map = {}
    flow_cv_map = {}
    
    for item in span_id_to_cv:
        for span_id, cv in item.items():
            span_cv_map[span_id] = cv
    
    for item in flow_id_to_cv:
        for flow_id, cv in item.items():
            flow_cv_map[flow_id] = cv
    
    # Get category vectors for filtered and retrieved items
    filtered_cv = []
    for item_id in filterlist:
        if item_id in span_cv_map:
            filtered_cv.append(span_cv_map[item_id])
        elif item_id in flow_cv_map:
            filtered_cv.append(flow_cv_map[item_id])
    
    retrieved_cv = []
    for item_id in retrievedlist:
        if item_id in span_cv_map:
            retrieved_cv.append(span_cv_map[item_id])
        elif item_id in flow_cv_map:
            retrieved_cv.append(flow_cv_map[item_id])
    
    if not filtered_cv or not retrieved_cv:
        return []
    
    # Compute normalizer
    normalizer = 0
    for k in retrieved_cv:
        for n in filtered_cv:
            if isinstance(k, list) and isinstance(n, list):
                normalizer += sum([k_i * n_j for k_i, n_j in zip(k, n)])
    
    if normalizer == 0:
        return []
    
    # Compute category vector percentages
    category_vector_percentages = []
    for k in retrieved_cv:
        if isinstance(k, list):
            cvp = sum([sum([k_i * n_j for k_i, n_j in zip(k, n)]) for n in filtered_cv if isinstance(n, list)]) / normalizer
            category_vector_percentages.append(cvp)
    
    print("Category Vector Percentages:", category_vector_percentages)
    return category_vector_percentages

def calculate_analytics(
    csv_path: str,
    module_7_filter_output: dict,
    module_7_retrieval_output: list,
    module_9_output: str = "",
    embed_model: str = "BAAI/bge-large-en-v1.5",
    device: str = "cuda"
) -> dict:
    """
    Wrapper function that calculates both category vector percentages and relevancy scores.
    
    Args:
        csv_path: Path to CSV file
        module_7_filter_output: Output from Module 7 Filter
        module_7_retrieval_output: Output from Module 7 Retrieval
        module_9_output: Output from Module 9 (final answer)
        embed_model: Sentence transformer model name
        device: Device for sentence transformers ("cuda" or "cpu")
    Returns:
        Dictionary containing category_vector_percentages and relevancy_scores
    """
    # Collect filtered IDs from filter_output
    filter_output = module_7_filter_output.get("filter_output", {})
    filtered_ids = []
    for hop_data in filter_output.values():
        spans = hop_data.get("span", [])
        flows = hop_data.get("flow", [])
        filtered_ids.extend(spans)
        filtered_ids.extend(flows)
    
    # Collect retrieved IDs from retrieval_output
    retrieved_ids = [item.get("id") for item in module_7_retrieval_output if item.get("id")]
    
    analytics_result = {}
    
    # Calculate category vector percentages
    try:
        category_vector_percentages = calculate_cat_vec_percent(
            csv_path=csv_path,
            filterlist=filtered_ids,
            retrievedlist=retrieved_ids
        )
        analytics_result["category_vector_percentages"] = category_vector_percentages
    except Exception as e:
        print(f"[Module 8] Error calculating category vector percentages: {e}")
        analytics_result["category_vector_percentages_error"] = str(e)
    
    # # Calculate relevancy scores
    # try:
    #     actual_device = get_device(device)
    #     relevancy_scores = calc_relevancy_scores(
    #         csv_path=csv_path,
    #         retrievedlist=retrieved_ids,
    #         final_ans=module_9_output,
    #         embed_model=embed_model,
    #         device=actual_device
    #     )
    #     # analytics_result["relevancy_scores"] = relevancy_scores
    # except Exception as e:
    #     print(f"[Module 8] Error calculating relevancy scores: {e}")
    #     analytics_result["relevancy_scores_error"] = str(e)
    
    return analytics_result


def calc_relevancy_scores(csv_path: str, retrievedlist: list, final_ans: str = "", embed_model: str = "BAAI/bge-large-en-v1.5", device: str = "cuda") -> list:
    """
    Calculate relevancy scores between final answer and retrieved text chunks.
    
    Args:
        csv_path: Path to CSV file containing labels, analysis, and label_specific_span_flow_metadata columns
        retrievedlist: List of IDs that were retrieved
        final_ans: Final answer text for relevancy scoring
        embed_model: Sentence transformer model name
        device: Device for sentence transformers ("cuda" or "cpu")
    
    Returns:
        List of relevancy scores
    """
    with open(csv_path, "r", encoding="utf-8") as f: 
        reader = csv.DictReader(f)
        transcripts_list = list(reader)
    # print("Rows loaded:", len(transcripts_list))
    
    doc = {
        "spans": [],
        "flows": []
    }
    for row_idx, row in enumerate(transcripts_list):
        
        # ---- these fields MUST exist in your CSV ----
        labels_str = row.get("labels", "")
        analysis_str = row.get("analysis", "")
        span_flow_str = row.get("label_specific_span_flow_metadata", "")
        
        # parse JSON
        labels = safe_load_json(labels_str)
        analysis = safe_load_json(analysis_str)
        label_specific_span_flow_metadata = safe_load_json(span_flow_str)
        
        spans_text_out, flows_text_out = extract_id_to_turnidx_with_text(label_specific_span_flow_metadata, labels)
        doc["spans"].append(spans_text_out)
        doc["flows"].append(flows_text_out)
    
    joined_spans = join_text_lists(doc, key_name="spans")
    joined_flows = join_text_lists(doc, key_name="flows")
    spans_final = []
    for i in joined_spans['spans']:
        for j in i:
            spans_final.append({"id": j, "text": i[j]})
    flows_final = []
    for i in joined_flows['flows']:
        for j in i:
            flows_final.append({"id": j, "text": i[j]})
    chunks = spans_final + flows_final
    
    id_text_map = {c['id']: c['text'] for c in chunks}
    
    # Check CUDA availability and adjust device if needed
    actual_device = get_device(device)
    print(f"Loading model {embed_model} on {actual_device}")
    model = SentenceTransformer(embed_model, device=actual_device)
    print(f"Model loaded on {actual_device}")

    if not final_ans:
        print("Warning: final_ans is empty, relevancy scores will be computed with empty string")
    
    # SentenceTransformer.encode() doesn't take device parameter - it uses the model's device
    final_ans_emb = model.encode(final_ans, convert_to_tensor=True, normalize_embeddings=True)
    
    retrieved_text = [id_text_map.get(id, "") for id in retrievedlist]
    retrieved_text_emb = model.encode(retrieved_text, convert_to_tensor=True, normalize_embeddings=True)
    
    # Ensure tensors are on the same device before matmul
    if final_ans_emb.device != retrieved_text_emb.device:
        retrieved_text_emb = retrieved_text_emb.to(final_ans_emb.device)
    
    relevancy_scores = torch.matmul(final_ans_emb, retrieved_text_emb.T).cpu().numpy().tolist()
    print("Relevancy Scores:", relevancy_scores)
    return relevancy_scores


def plot_category_vector_percentages(category_vector_percentages: list, output_path: str = "category_vector_pie.png"):
    """
    Create a pie chart from category vector percentages.
    
    Args:
        category_vector_percentages: List of percentages to display
        output_path: Path to save the pie chart image
    """
    if not category_vector_percentages or len(category_vector_percentages) == 0:
        print("Warning: category_vector_percentages is empty, cannot create pie chart")
        return
    
    # Create labels for each slice
    labels = [f"Retrieved Item {i+1}" for i in range(len(category_vector_percentages))]
    
    # Convert to percentages (multiply by 100)
    percentages = [p * 100 for p in category_vector_percentages]
    
    # Create pie chart
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Set3(range(len(percentages)))
    
    wedges, texts, autotexts = ax.pie(
        percentages,
        labels=labels,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        textprops={'fontsize': 10}
    )
    
    # Enhance text readability
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    
    ax.set_title("Category Vector Distribution", fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[PIE CHART] Saved to {output_path}")
    plt.close()


def normalize_relevancy_scores(relevancy_scores: list) -> list:
    """
    Normalize relevancy scores by their sum.
    
    Args:
        relevancy_scores: List of relevancy scores (can be floats or lists)
    
    Returns:
        List of normalized scores (each score divided by total sum)
    """
    if not relevancy_scores or len(relevancy_scores) == 0:
        print("Warning: relevancy_scores is empty, cannot normalize")
        return []
    
    # Flatten scores if they are nested lists
    flat_scores = []
    for score in relevancy_scores:
        if isinstance(score, (list, tuple)):
            flat_scores.extend([abs(s) for s in score])
        else:
            flat_scores.append(abs(score))
    
    # Calculate sum
    total_sum = sum(flat_scores)
    
    if total_sum == 0:
        print("Warning: sum of relevancy scores is 0, cannot normalize")
        return []
    
    # Normalize
    normalized = [score / total_sum for score in flat_scores]
    
    print(f"[NORMALIZE] Total relevancy sum: {total_sum:.4f}")
    print(f"[NORMALIZE] Normalized relevancy scores: {normalized}")
    
    return normalized


def plot_normalized_relevancy_scores(relevancy_scores: list, output_path: str = "relevancy_pie.png"):
    """
    Create a pie chart from normalized relevancy scores.
    
    Args:
        relevancy_scores: List of relevancy scores to normalize and visualize
        output_path: Path to save the pie chart image
    """
    if not relevancy_scores or len(relevancy_scores) == 0:
        print("Warning: relevancy_scores is empty, cannot create pie chart")
        return
    
    # Normalize scores
    normalized = normalize_relevancy_scores(relevancy_scores)
    
    if not normalized:
        print("Warning: normalized scores are empty, cannot create pie chart")
        return
    
    # Create labels for each slice
    labels = [f"Item {i+1}" for i in range(len(normalized))]
    
    # Convert to percentages (multiply by 100)
    percentages = [p * 100 for p in normalized]
    
    # Create pie chart
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Pastel1(range(len(percentages)))
    
    wedges, texts, autotexts = ax.pie(
        percentages,
        labels=labels,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        textprops={'fontsize': 10}
    )
    
    # Enhance text readability
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    
    ax.set_title("Normalized Relevancy Score Distribution", fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[PIE CHART] Saved to {output_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate category vector percentages and relevancy scores")
    parser.add_argument("--csv", required=True, help="Path to CSV file containing labels, analysis, and label_specific_span_flow_metadata")
    parser.add_argument("--filterlist",required=True, help="Path to JSON file or JSON string containing list of filtered IDs")
    parser.add_argument("--retrievedlist", required=True, help="Path to JSON file or JSON string containing list of retrieved IDs")
    parser.add_argument("--final_ans", required=True, help="Add final output for relevancy")
    parser.add_argument("--embed-model", default="BAAI/bge-large-en-v1.5", help="Sentence transformer model name")
    parser.add_argument("--output", help="Path to output JSON file (optional, prints to stdout if not provided)")
    parser.add_argument("--device", default="cuda", help="Device for sentence transformers (cuda or cpu)")
    args = parser.parse_args()
    
    result = {}
    
    # Load filterlist and retrievedlist
    try:
        try:
            with open(args.filterlist, 'r', encoding='utf-8') as f:
                filterlist = json.load(f)
        except FileNotFoundError:
            filterlist = json.loads(args.filterlist)
        if not isinstance(filterlist, list):
            print("Error: filterlist must be a JSON array", file=sys.stderr)
            sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format for filterlist: {e}", file=sys.stderr)
        sys.exit(1)
    
    try:
        try:
            with open(args.retrievedlist, 'r', encoding='utf-8') as f:
                retrievedlist = json.load(f)
        except FileNotFoundError:
            retrievedlist = json.loads(args.retrievedlist)
        if not isinstance(retrievedlist, list):
            print("Error: retrievedlist must be a JSON array", file=sys.stderr)
            sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format for retrievedlist: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Calculate category vector percentages
    try:
        category_vector_percentages = calculate_cat_vec_percent(
            args.csv,
            filterlist,
            retrievedlist
        )
        result["category_vector_percentages"] = category_vector_percentages
    except Exception as e:
        print(f"Error calculating category vector percentages: {e}", file=sys.stderr)
        result["category_vector_percentages_error"] = str(e)
    
    # Calculate relevancy scores
    try:
        actual_device = get_device(args.device)
        relevancy_scores = calc_relevancy_scores(
            args.csv,
            retrievedlist,
            args.final_ans,  # final_ans is empty string by default
            args.embed_model,
            actual_device
        )
        result["relevancy_scores"] = relevancy_scores
    except Exception as e:
        print(f"Error calculating relevancy scores: {e}", file=sys.stderr)
        result["relevancy_scores_error"] = str(e)
        sys.exit(1)
    
    # Output results
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to {args.output}")
        
        # Create pie chart if category_vector_percentages exist
        if "category_vector_percentages" in result and result["category_vector_percentages"]:
            pie_output = args.output.replace('.json', '_pie.png')
            plot_category_vector_percentages(result["category_vector_percentages"], pie_output)
        
        # Create pie chart for normalized relevancy scores if they exist
        if "relevancy_scores" in result and result["relevancy_scores"]:
            relevancy_pie_output = args.output.replace('.json', '_relevancy_pie.png')
            plot_normalized_relevancy_scores(result["relevancy_scores"], relevancy_pie_output)
    else:
        print("\n" + json.dumps(result, indent=2))
        
        # Create pie chart if category_vector_percentages exist
        if "category_vector_percentages" in result and result["category_vector_percentages"]:
            plot_category_vector_percentages(result["category_vector_percentages"], "category_vector_pie.png")
        
        # Create pie chart for normalized relevancy scores if they exist
        if "relevancy_scores" in result and result["relevancy_scores"]:
            plot_normalized_relevancy_scores(result["relevancy_scores"], "relevancy_pie.png")