import json
import uuid
import pandas as pd
from dotenv import load_dotenv
import os
import math
import category_vector as cv

load_dotenv()

def clean_json(s: str):
    s = s.strip()
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1]
    s = s.replace('""', '"')
    return s

def handle_empty_data(raw_data):
    return (raw_data is None or (isinstance(raw_data, float) and math.isnan(raw_data)))

def validate_global_entities(global_entities):
    if not isinstance(global_entities, dict):
        return False
    for category, items in global_entities.items():
        if not isinstance(items, dict):
            return False
        for name, idx_list in items.items():
            if not isinstance(idx_list, list):
                return False
    return True

def filter_entities(global_entities, active_indices): 
    output = {}

    if not isinstance(global_entities, dict):
        return output
    for category, items in global_entities.items():
        if not isinstance(items, dict):
            continue
        cat = {}
        for name, idx_list in items.items():
            if not isinstance(idx_list, list):
                continue
            valid = [idx for idx in idx_list if idx in active_indices]
            if valid:
                cat[name] = valid
        if cat:
            output[category] = cat
    return output

def process_span_flow(turns, meta):
    """
    Orchestrates the creation of metadata for a specific span or flow.
    """
    global_entities = meta.get("entity", {})
    active_indices = [str(t.get("turn_idx")) for t in turns]

    combined_vec, top_b, top_c = cv.compute_vectors_and_labels(turns)

    span_flow_meta = {
        "category_vector": combined_vec,
        "id": str(uuid.uuid4()),
        "turn_idx": active_indices,
        "label": {
            "business_label": top_b,
            "conversational_markers": top_c,
            "entity": filter_entities(global_entities, active_indices)
        }
    }
    return span_flow_meta

def main():
    csv_path = os.getenv("DATASET_PATH")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    if "label_specific_span_flow_metadata" not in df.columns:
        df["label_specific_span_flow_metadata"] = None

    for idx, row in df.iterrows():
        raw_analysis = row.get("analysis")
        raw_meta = row.get("inferenced_metadata")

        # if raw_analysis is None or (isinstance(raw_analysis, float) and math.isnan(raw_analysis)):
        #     continue
        # if raw_meta is None or (isinstance(raw_meta, float) and math.isnan(raw_meta)):
        #     continue

        if(handle_empty_data(raw_analysis) or handle_empty_data(raw_meta)): 
            continue

        try:
            if isinstance(raw_analysis, str):
                analysis_list = json.loads(raw_analysis)
            elif isinstance(raw_analysis, list):
                analysis_list = raw_analysis
            else:
                continue

            if isinstance(raw_meta, str):
                meta_clean = clean_json(raw_meta)
                meta_dict = json.loads(meta_clean)
            elif isinstance(raw_meta, dict):
                meta_dict = raw_meta
            else:
                continue
        except json.JSONDecodeError:
            print(f"Skipping row {idx}: JSON Decode Error")
            continue

        if not validate_global_entities(meta_dict.get("entity", {})):
            print(f"Skipping row {idx}: invalid entity structure detected")
            continue

        span_analysis_list = analysis_list.get("spans", [])
        flow_analysis_dict = analysis_list.get("flows", {})

        # Process Spans
        all_span_metadata = []
        for span_block in span_analysis_list:
            span_meta = process_span_flow(span_block, meta_dict)
            all_span_metadata.append(span_meta)

        # Process Flows
        all_flow_metadata = []
        for flow_key, flow_turns in flow_analysis_dict.items():
            flow_meta = process_span_flow(flow_turns, meta_dict)
            all_flow_metadata.append({flow_key: flow_meta})

        df.at[idx, "label_specific_span_flow_metadata"] = json.dumps({
            "spans": all_span_metadata,
            "flows": all_flow_metadata
        })

        print(f"Row {idx}: spans={len(all_span_metadata)}, flows={len(all_flow_metadata)} processed")

    df.to_csv(csv_path, index=False)
    print("\nALL ROWS & ALL SPANS/FLOWS PROCESSED SUCCESSFULLY")

if __name__ == "__main__":
    main()