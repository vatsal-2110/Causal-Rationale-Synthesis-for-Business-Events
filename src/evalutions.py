import pandas as pd
import time
import json
import os
from typing import Dict, List, Callable
from evaluation.utils_metrics import (
    causal_alignment_score,
    semantic_relevance_score,
    response_accuracy,
    response_completeness,
    error_rate,
    multi_hop_handling_accuracy,
    out_of_scope_handling_accuracy,
    faithfulness_score,
    evidence_match_score,
    groundedness_score,
    follow_up_connection_score
)
# from module_4.embedding import extract_id_to_turnidx_with_text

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


def load_answer_query_function(baseline_version: str) -> Callable:
    """
    Load the appropriate answer_query function based on baseline version.
    
    Args:
        baseline_version: String indicating which baseline version to use
        
    Returns:
        The answer_query function from the specified baseline module
    """
    if baseline_version == "baseline_rag_D":
        from baseline_rag_D.query import answer_query
    elif baseline_version == "baseline_rag_H":
        from baseline_rag_H.query import answer_query
    elif baseline_version == "baseline_rag_HC":
        from baseline_rag_HC.query import answer_query
    elif baseline_version == "baseline_rag_DC":
        from baseline_rag_DC.query import answer_query
    else:
        raise ValueError(f"Unknown baseline version: {baseline_version}")
    
    return answer_query


def extract_evidence_from_citations(
    citations_list: List[str],
    evidence_row: pd.Series,
    labels_obj: Dict
) -> List[str]:
    """
    Extract evidence text from citations using extract_id_to_turnidx_with_text.
    
    Args:
        citations_list: List of citation IDs
        evidence_row: Row from evidence dataframe containing metadata
        labels_obj: Parsed labels object
        
    Returns:
        List of evidence text strings
    """
    evidence = [""]  # Default to blank text
    
    label_specific_meta_str = evidence_row.get("label_specific_span_flow_metadata", "")
    
    try:
        # Parse label_specific_span_flow_metadata
        if isinstance(label_specific_meta_str, str):
            label_specific_meta = json.loads(label_specific_meta_str)
        else:
            label_specific_meta = label_specific_meta_str
        
        # Build data structure from citations
        spans_data = []
        for citation_id in citations_list:
            # Find matching span in label_specific_span_flow_metadata
            for span_meta in label_specific_meta.get("spans", []):
                if span_meta.get("id") == str(citation_id):
                    spans_data.append({
                        "id": str(citation_id),
                        "turn_idx": span_meta.get("turn_idx", [])
                    })
                    break
        
        # Call extract_id_to_turnidx_with_text
        if spans_data:
            data = {"spans": spans_data}
            spans_text_out, flows_text_out = extract_id_to_turnidx_with_text(data, labels_obj)
            
            # Collect all evidence text from citations
            evidence = []
            for citation_id in citations_list:
                citation_texts = spans_text_out.get(str(citation_id), [])
                if citation_texts:
                    evidence.extend([text for text in citation_texts if text.strip()])
            
            # If no evidence found, use blank text
            if not evidence:
                evidence = [""]
    except (json.JSONDecodeError, KeyError, AttributeError) as e:
        evidence = [""]
    
    return evidence

def extract_evidence_from_faiss(
    citations_list: List[str],
    faiss_db_dir: str = "data/db_baseline_2/faiss",
    mapping_filename: str = "data/db_baseline_2/span_mapping.json"
) -> List[str]:
    """
    Extract evidence text from citations by looking up IDs in FAISS database.
    
    This function retrieves evidence from the span_mapping.json file that maps
    span IDs to their text content. The FAISS database stores embeddings and
    uses span_mapping.json to map IDs to actual text.
    
    Args:
        citations_list: List of citation IDs (span_ids) to look up in FAISS database
        faiss_db_dir: Directory containing the FAISS database files (default: "data/db_baseline_2")
        mapping_filename: Name of the span mapping JSON file (default: "span_mapping.json")
        
    Returns:
        List of evidence text strings (documents stored in FAISS mapping for the given IDs).
        Returns empty string if ID not found.
    """
    evidence = [""]  # Default to blank text
    
    if not citations_list:
        return evidence
    
    try:
        # Construct path to span_mapping.json
        mapping_path = os.path.join(faiss_db_dir, mapping_filename)
        
        # Check if mapping file exists
        if not os.path.exists(mapping_path):
            print(f"[extract_evidence_from_faiss] Mapping file not found at {mapping_path}")
            return evidence
        
        # Load span mapping
        with open(mapping_path, "r", encoding="utf-8") as f:
            span_map = json.load(f)
        
        # Look up each citation ID in the mapping
        evidence = []
        for citation_id in citations_list:
            citation_id_str = str(citation_id)
            
            # Check if ID exists in mapping
            if citation_id_str in span_map:
                span_data = span_map[citation_id_str]
                
                # Extract text from span_data
                # span_data can be either:
                # - {"text": "...", "meta": {...}} (dict format)
                # - or just a string (if stored differently)
                if isinstance(span_data, dict):
                    text = span_data.get("text", "")
                elif isinstance(span_data, str):
                    text = span_data
                else:
                    text = str(span_data)
                
                # Add non-empty text to evidence
                if text and text.strip():
                    evidence.append(text.strip())
            # If ID not found, skip it (don't add empty string for each missing ID)
        
        # If no evidence found, return default blank text
        if not evidence:
            evidence = [""]
            
    except json.JSONDecodeError as e:
        print(f"[extract_evidence_from_faiss] JSON decode error: {e}")
        evidence = [""]
    except FileNotFoundError as e:
        print(f"[extract_evidence_from_faiss] File not found: {e}")
        evidence = [""]
    except Exception as e:
        # On any other error, return default blank text
        print(f"[extract_evidence_from_faiss] Error: {e}")
        evidence = [""]
    
    return evidence

def process_single_query(
    row: pd.Series,
    idx: int,
    answer_query: Callable,
    evidence_df: pd.DataFrame
) -> Dict:
    """
    Process a single query and compute all metrics.
    
    Args:
        row: DataFrame row containing query information
        idx: Index of the row
        answer_query: Function to answer queries
        evidence_df: DataFrame containing evidence data
        
    Returns:
        Dictionary containing all computed metrics and results
    """
    q = row["primary_query"]
    q_difficulty = row["difficulty"]
    relation=row["relation"]
    # Get answer and measure response time
    
    time_start = time.time()
    res = answer_query(q)
    time_end = time.time()
    response_time = time_end - time_start
    
    answer = res["answer"]
    citations = res["citations"]

    m=row["followup_query"]
    time_start_followup = time.time()
    res_followup = answer_query(m,memory=q+answer)
    time_end_followup = time.time()
    response_time_followup = time_end_followup - time_start_followup
    answer_followup=res_followup["answer"]
    evidence_followup=res_followup["citations"]

    # Extract evidence
    evidence = [""]  # Default to blank text
    if idx < len(evidence_df):
        evidence_row = evidence_df.iloc[idx]
        labels_str = evidence_row.get("labels", "")
        try:
            # Parse labels
            if isinstance(labels_str, str):
                labels_obj = json.loads(labels_str)
            else:
                labels_obj = labels_str
            
            # evidence = extract_evidence_from_faiss(citations)
            evidence = extract_evidence_from_citations(citations,evidence_row,labels_obj)
            # evidence = ""
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            evidence = [""]
    
    # Compute all metrics
    metrics = {
        "answer": answer,
        "response_time": response_time,
        "causal_alignment_score": causal_alignment_score(q, answer, evidence),
        "faithfulness_score": faithfulness_score(answer, evidence),
        "evidence_match_score": evidence_match_score(answer, evidence),
        "groundedness_score": groundedness_score(answer, evidence),
        "semantic_relevance_score": semantic_relevance_score(q, answer),
        "response_accuracy": response_accuracy(q, answer),
        "response_completeness": response_completeness(q, answer),
        "error_rate": error_rate(q, answer),
        "multi_hop_handling_accuracy": multi_hop_handling_accuracy(q, answer, q_difficulty),
        "out_of_scope_handling_accuracy": out_of_scope_handling_accuracy(q, answer, q_difficulty),
        "answer_followup": answer_followup,
        "response_time_followup": response_time_followup,
        "causal_alignment_score_followup": causal_alignment_score(m, answer_followup, evidence_followup),
        "faithfulness_score_followup": faithfulness_score(answer_followup, evidence_followup),
        "evidence_match_score_followup": evidence_match_score(answer_followup, evidence_followup),
        "groundedness_score_followup": groundedness_score(answer_followup, evidence_followup),
        "semantic_relevance_score_followup": semantic_relevance_score(m, answer_followup),
        "response_accuracy_followup": response_accuracy(m, answer_followup),
        "response_completeness_followup": response_completeness(m, answer_followup),
        "error_rate_followup": error_rate(m, answer_followup),
        "multi_hop_handling_accuracy_followup": multi_hop_handling_accuracy(m, answer_followup, q_difficulty),
        "out_of_scope_handling_accuracy_followup": out_of_scope_handling_accuracy(m, answer_followup, q_difficulty),
        "follow_up_connection_score_followup":follow_up_connection_score(q,answer,m,answer_followup,relation)

    }
    
    return metrics


def evaluate_queries(
    baseline_version: str,
    input_file: str = "data/queries_dual.csv",
    output_file: str = None,
    evidence_file: str = "data/output-final.csv"
) -> pd.DataFrame:
    """
    Evaluate queries using the specified baseline version.
    Supports incremental saving and resume functionality.
    
    Args:
        baseline_version: String indicating which baseline version to use
        input_file: Path to input CSV file with queries
        output_file: Path to output CSV file (if None, auto-generated)
        evidence_file: Path to evidence CSV file
        
    Returns:
        DataFrame with evaluation results
    """
    # Load answer_query function
    answer_query = load_answer_query_function(baseline_version)
    
    # Generate output file name if not provided
    if output_file is None:
        output_file = f"data/{baseline_version}_eval.csv"
    
    # Load data
    evidence_df = pd.read_csv(evidence_file)
    df = pd.read_csv(input_file)
    
    # Check if output file exists and load it to resume
    start_idx = 0
    if os.path.exists(output_file):
        try:
            existing_df = pd.read_csv(output_file)
            # Check if the existing file has the same number of rows and metric columns
            # We'll check if 'answer' column exists and has non-null values to determine progress
            if len(existing_df) == len(df) and 'answer' in existing_df.columns:
                # Find the first row that hasn't been processed (has null/empty answer)
                for idx in range(len(existing_df)):
                    if pd.isna(existing_df.loc[idx, 'answer']) or existing_df.loc[idx, 'answer'] == '':
                        start_idx = idx
                        break
                else:
                    # All rows processed
                    print(f"All rows already processed. Returning existing results from {output_file}")
                    return existing_df
                
                # Copy existing results to df
                for col in existing_df.columns:
                    if col not in df.columns:
                        df[col] = existing_df[col]
                    else:
                        # Update existing columns with non-null values from existing_df
                        mask = ~pd.isna(existing_df[col])
                        df.loc[mask, col] = existing_df.loc[mask, col]
                
                print(f"Resuming from row {start_idx + 1} (0-indexed: {start_idx})")
            else:
                # File exists but structure doesn't match, start fresh
                print(f"Output file exists but structure doesn't match. Starting fresh.")
                start_idx = 0
        except Exception as e:
            print(f"Error loading existing output file: {e}. Starting fresh.")
            start_idx = 0
    
    # Process each query starting from start_idx
    processed_count = start_idx
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        try:
            metrics = process_single_query(row, idx, answer_query, evidence_df)
            
            # Update the dataframe with metrics for this row
            for col, value in metrics.items():
                df.at[idx, col] = value
            
            # Save after each row is processed
            df.to_csv(output_file, index=False)
            
            processed_count += 1
            print("---------------------------------")
            print(f"Row {processed_count} processed and saved (index: {idx})")
            print("---------------------------------")
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            print("Saving progress before continuing...")
            df.to_csv(output_file, index=False)
            # Optionally re-raise or continue based on preference
            # For now, we'll continue to next row
            continue
    
    print(f"Evaluation complete. Results saved to {output_file}")
    return df


def main():
    """
    Main wrapper function that calls evaluate_queries with default parameters.
    Change BASELINE_VERSION to evaluate different baseline versions.
    """
    # CHANGE THIS FOR DIFFERENT BASELINE VERSIONS
    BASELINE_VERSION = "baseline_rag_HC"
    
    INPUT_FILE = "data/queries_dual.csv"
    OUTPUT_FILE = f"data/{BASELINE_VERSION}_eval.csv"
    EVIDENCE_FILE = "data/output-final.csv"
    
    evaluate_queries(
        baseline_version=BASELINE_VERSION,
        input_file=INPUT_FILE,
        output_file=OUTPUT_FILE,
        evidence_file=EVIDENCE_FILE
    )


if __name__ == "__main__":
    main()