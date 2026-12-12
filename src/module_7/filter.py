import pandas as pd
import json
import ast
import sys
import argparse
import time
def filter_business_node(labels: set, label_obj: dict, item_id: str, output_list: list):
    """Filter business labels from label_obj and add matching IDs to output_list."""
    if labels:
        business_labels = label_obj.get("business_label", [])
        if isinstance(business_labels, list) and any(label in labels for label in business_labels):
            if item_id and item_id not in output_list:
                output_list.append(item_id)

def filter_convo_node(labels: set, label_obj: dict, item_id: str, output_list: list):
    """Filter conversational markers from label_obj and add matching IDs to output_list."""
    if labels:
        conv_labels = label_obj.get("conversational_markers", [])
        if isinstance(conv_labels, list) and any(label in labels for label in conv_labels):
            if item_id and item_id not in output_list:
                output_list.append(item_id)

def filter_entity_node(labels: set, inferred_metadata: dict, item_id: str, output_list: list):
    """Filter entity labels from inferred_metadata and add matching IDs to output_list."""
    if labels and inferred_metadata:
        entity_data = inferred_metadata.get("entity", {})
        # Create expanded search set: full labels + individual words from labels
        entity_search_terms = set()
        for label in labels:
            entity_search_terms.add(label.lower())
            # Split label by spaces and add individual words
            words = label.split()
            entity_search_terms.update([word.lower() for word in words])
        
        for entity_type, entity_values in entity_data.items():
            for entity_value, turn_indices in entity_values.items():
                if entity_value.lower() in entity_search_terms:
                    if item_id and item_id not in output_list:
                        output_list.append(item_id)
                    return

def filter_resolution_node(labels: set, inferred_metadata: dict, item_id: str, output_list: list):
    """Filter resolution labels from inferred_metadata and add matching IDs to output_list."""
    if labels and inferred_metadata:
        resolved_value = inferred_metadata.get("resolved", "")
        if resolved_value and resolved_value.lower() in [label.lower() for label in labels]:
            if item_id and item_id not in output_list:
                output_list.append(item_id)

def filter_escaltion_node(labels: set, inferred_metadata: dict, item_id: str, output_list: list):
    """Filter escalation labels from inferred_metadata and add matching IDs to output_list."""
    if labels and inferred_metadata:
        escalation_value = inferred_metadata.get("need_escalation", "")
        if escalation_value and escalation_value.lower() in [label.lower() for label in labels]:
            if item_id and item_id not in output_list:
                output_list.append(item_id)

def filter_plan(query_json: dict, csv_file: str = "data/short_updated.csv") -> dict:
    """
    Filter spans and flows from CSV based on labels in the planner response, per hop.
    
    Args:
        query_json: JSON object containing planner_response with hops and steps
        csv_file: Path to CSV file containing span_flow_metadata column
    
    Returns:
        Dictionary keyed by hop number (part_id), each containing "span" and "flow" lists of matching IDs
        Format: {1: {"span": [...], "flow": [...]}, 2: {"span": [...], "flow": [...]}, ...}
    """
    start_time = time.time()
    print(f"[TIMER] Starting filter_plan")
    
    output_json = {}
    info_json = {"unseen": [], "unans": []}
    
    hops = query_json.get("planner_response", {}).get("hops", [])
    print(f"[PROGRESS] Found {len(hops)} hops to process")
    
    # Read CSV once (avoid re-reading per hop)
    csv_start = time.time()
    try:
        df = pd.read_csv(csv_file)
        csv_time = time.time() - csv_start
        print(f"[TIMER] CSV read completed in {csv_time:.2f}s")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        df = None

    # Build id -> temporal_vector map once so we don't scan CSV per hop
    temporal_start = time.time()
    id_temporal = {}
    if df is not None and "analysis" in df.columns:
        for row_idx in range(len(df)):
            try:
                span_flow_metadata_str = df.loc[row_idx, "span_flow_metadata"]
                if isinstance(span_flow_metadata_str, str):
                    span_flow_metadata = json.loads(span_flow_metadata_str)
                elif isinstance(span_flow_metadata_str, dict):
                    span_flow_metadata = span_flow_metadata_str
                else:
                    continue
            except (json.JSONDecodeError, TypeError, KeyError):
                continue

            try:
                analysis_str = df.loc[row_idx, "analysis"]
                if isinstance(analysis_str, str):
                    analysis_json = json.loads(analysis_str)
                elif isinstance(analysis_str, dict):
                    analysis_json = analysis_str
                else:
                    analysis_json = None
            except (json.JSONDecodeError, TypeError, KeyError):
                analysis_json = None

            if not isinstance(analysis_json, dict):
                continue

            temporal_vector = analysis_json.get("temporal_vector")
            if temporal_vector is None:
                continue

            spans = span_flow_metadata.get("spans", []) if isinstance(span_flow_metadata, dict) else []
            for span in spans:
                sid = span.get("id")
                if sid and sid not in id_temporal:
                    id_temporal[sid] = temporal_vector

            flows = span_flow_metadata.get("flows", []) if isinstance(span_flow_metadata, dict) else []
            for flow in flows:
                # flows are usually list of dicts
                if isinstance(flow, dict):
                    for _, flow_data in flow.items():
                        fid = flow_data.get("id")
                        if fid and fid not in id_temporal:
                            id_temporal[fid] = temporal_vector

    temporal_time = time.time() - temporal_start
    print(f"[TIMER] Temporal vector map built in {temporal_time:.2f}s")
    print(f"[PROGRESS] Mapped {len(id_temporal)} span/flow IDs with temporal vectors")

    # Process each hop separately
    hop_start = time.time()
    for hop in hops:
        part_id = hop.get("part_id")
        if part_id is None:
            continue

        print(f"[PROGRESS] Processing hop {part_id}")

        # Check if this hop is temporal
        hop_temporal_label = hop.get("temporal", "")
        is_temporal_hop = isinstance(hop_temporal_label, str) and hop_temporal_label.lower() == "temporal"

        # Initialize output for this hop
        hop_output = {
            "span": [],
            "flow": [],
            # Store temporal vectors at the same level as spans and flows
            "temporal": []
        }
        # Capture queries for unseen / unanswerable hops
        hop_query = hop.get("part_query") or hop.get("query")
        if hop.get("seen") == "unseen" and hop_query:
            info_json["unseen"].append(hop_query)
        if hop.get("ans") == "unans" and hop_query:
            info_json["unans"].append(hop_query)

        # Collect labels from this hop's steps
        business_labels = set()
        conversation_labels = set()
        escalation_labels = set()
        resolution_labels = set()
        entity_labels = set()
        
        plan = hop.get("plan", {})
        steps = plan.get("steps", {})
        
        if isinstance(steps, dict):
            steps_list = steps.values()
        elif isinstance(steps, list):
            steps_list = steps
        else:
            output_json[part_id] = hop_output
            continue
        
        # Collect labels by type from this hop's steps
        for step in steps_list:
            step_type = step.get("type", "")
            labels = step.get("label", [])
            
            if step_type == "business":
                business_labels.update(labels)
            elif step_type == "conversation" or step_type == "convo":
                conversation_labels.update(labels)
            elif step_type == "escalation":
                escalation_labels.update(labels)
            elif step_type == "resolution":
                resolution_labels.update(labels)
            elif step_type == "entity":
                entity_labels.update(labels)
        
        print(f"[PROGRESS]   Business: {len(business_labels)}, Conversation: {len(conversation_labels)}, Entity: {len(entity_labels)}, Resolution: {len(resolution_labels)}, Escalation: {len(escalation_labels)}")
        
        # If no labels found for this hop, add empty result
        if not any([business_labels, conversation_labels, escalation_labels, resolution_labels, entity_labels]):
            print(f"[PROGRESS]   No labels found, skipping hop {part_id}")
            output_json[part_id] = hop_output
            continue
        # First pass: collect span and flow IDs based on labels
        try:
            for row_idx in range(len(df)):
                span_flow_metadata_str = df.loc[row_idx, "span_flow_metadata"]
                try:
                    if isinstance(span_flow_metadata_str, str):
                        span_flow_metadata = json.loads(span_flow_metadata_str)
                    elif isinstance(span_flow_metadata_str, dict):
                        span_flow_metadata = span_flow_metadata_str
                    else:
                        continue
                except (json.JSONDecodeError, TypeError):
                    continue

                # Get inferred_metadata for entity/resolution/escalation matching
                inferred_metadata_str = df.loc[row_idx, "inferenced_metadata"]
                inferred_metadata = {}
                if entity_labels or resolution_labels or escalation_labels:
                    try:
                        if isinstance(inferred_metadata_str, str):
                            inferred_metadata = json.loads(inferred_metadata_str)
                        elif isinstance(inferred_metadata_str, dict):
                            inferred_metadata = inferred_metadata_str
                    except (json.JSONDecodeError, TypeError):
                        pass

                # Check spans
                spans = span_flow_metadata.get("spans", [])
                for span in spans:
                    label_obj = span.get("label", {})
                    span_id = span.get("id")

                    filter_business_node(business_labels, label_obj, span_id, hop_output["span"])
                    filter_convo_node(conversation_labels, label_obj, span_id, hop_output["span"])
                    filter_entity_node(entity_labels, inferred_metadata, span_id, hop_output["span"])
                    filter_resolution_node(resolution_labels, inferred_metadata, span_id, hop_output["span"])
                    filter_escaltion_node(escalation_labels, inferred_metadata, span_id, hop_output["span"])

                # # Check flows
                # flows = span_flow_metadata.get("flows", [])
                # for flow in flows:
                #     for category_name, flow_data in flow.items():
                #         label_obj = flow_data.get("label", {})
                #         flow_id = flow_data.get("id")

                #         filter_business_node(business_labels, label_obj, flow_id, hop_output["flow"])
                #         filter_convo_node(conversation_labels, label_obj, flow_id, hop_output["flow"])
                #         filter_entity_node(entity_labels, inferred_metadata, flow_id, hop_output["flow"])
                #         filter_resolution_node(resolution_labels, inferred_metadata, flow_id, hop_output["flow"])
                #         filter_escaltion_node(escalation_labels, inferred_metadata, flow_id, hop_output["flow"])

            # For temporal hops: fetch temporal vectors from prebuilt id_temporal map
            if is_temporal_hop and id_temporal:
                target_ids = set(hop_output["span"]) | set(hop_output["flow"])
                if target_ids:
                    for tid in target_ids:
                        if tid in id_temporal:
                            tv = id_temporal[tid]
                            if tv is not None and tv not in hop_output["temporal"]:
                                hop_output["temporal"].append(tv)

        except Exception as e:
            print(f"Error processing CSV file for hop {part_id}: {e}")
            hop_output = {"span": [], "flow": [], "temporal": []}
        
        # Store results for this hop
        print(f"[PROGRESS]   Hop {part_id} results: {len(hop_output['span'])} spans, {len(hop_output['flow'])} flows, {len(hop_output['temporal'])} temporal vectors")
        output_json[part_id] = hop_output
    
    hop_time = time.time() - hop_start
    total_time = time.time() - start_time
    print(f"[TIMER] Hop processing completed in {hop_time:.2f}s")
    print(f"[TIMER] Total execution time: {total_time:.2f}s")
    print(f"[PROGRESS] Final results: {len(output_json)} hops processed, {len(info_json['unseen'])} unseen, {len(info_json['unans'])} unanswerable")
    
    return {"filter_output": output_json, "info_json": info_json}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter spans and flows from CSV based on planner response")
    parser.add_argument("query_json", help="Path to JSON file or JSON string containing planner_response")
    parser.add_argument("--csv", default="data/output-final.csv", help="Path to CSV file (default: data/short_updated.csv)")
    parser.add_argument("--output", help="Path to output JSON file (optional, prints to stdout if not provided)")
    
    args = parser.parse_args()
    
    # Load query JSON
    try:
        try:
            with open(args.query_json, 'r', encoding='utf-8') as f:
                query_json = json.load(f)
        except FileNotFoundError:
            # If file not found, try parsing as JSON string
            query_json = json.loads(args.query_json)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading query JSON: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Run filter
    try:
        result = filter_plan(query_json, args.csv)
        
        # Output results
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2)
            print(f"Results saved to {args.output}")
        else:
            print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

