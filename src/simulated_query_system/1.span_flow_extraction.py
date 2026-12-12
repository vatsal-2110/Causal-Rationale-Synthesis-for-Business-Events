import pandas as pd
import json
from collections import defaultdict

# --- 1. Helper Functions (No changes needed here, they calculate median turn IDs and causal scores) ---

def find_median_turn_ids(turn_ids):
    if not turn_ids:
        return []
    sorted_indices = sorted([int(i) for i in turn_ids])
    n = len(sorted_indices)
    if n % 2 == 1:
        median_index = sorted_indices[n // 2]
        return [str(median_index)]
    else:
        median_index_1 = sorted_indices[n // 2 - 1]
        median_index_2 = sorted_indices[n // 2]
        return [str(median_index_1), str(median_index_2)]

def check_span_causal_score(median_turn_ids, labels_data):
    if not median_turn_ids:
        return False
    for turn_id in median_turn_ids:
        if turn_id in labels_data:
            causal_score = labels_data[turn_id].get("causal_score", 0)
            if causal_score < 70:
                return False
        else:
            return False 
    return True

def extract_turns_and_entities(row):
    """
    Processes a single row and returns the necessary data for aggregation.
    The primary change is that all_span_turns is now a LIST OF LISTS, 
    where each inner list is an ordered turn sequence from one qualifying span.
    """
    try:
        labels_data = json.loads(str(row['labels']))
        span_flow_data = json.loads(str(row['span_flow_metadata']))
        metadata = json.loads(str(row['metadata']))
    except json.JSONDecodeError:
        return None, None, [], [], defaultdict(lambda: defaultdict(list))

    # CHANGE: Store turn sequences as lists of lists/sequences
    all_span_sequences = []
    span_entities = defaultdict(lambda: defaultdict(list))
    first_business_label = None

    # --- Process Spans ---
    for span in span_flow_data.get('spans', []):
        turn_ids = span.get('turn_idx', [])
        median_ids = find_median_turn_ids(turn_ids)
        
        if check_span_causal_score(median_ids, labels_data):
            
            # Extract turns in the order they appear in turn_ids (original order)
            span_sequence = [
                labels_data.get(turn_id, {}).get('turn', '')
                for turn_id in turn_ids
            ]
            
            # Append the sequence as a single item
            all_span_sequences.append(span_sequence)
            
            # Extract and aggregate entities
            entities = span['label'].get('entity', {})
            for entity_type, entity_map in entities.items():
                for value, ids in entity_map.items():
                    span_entities[entity_type][value].extend(ids)

            # Capture the FIRST qualifying business label
            if first_business_label is None:
                business_labels = span['label'].get('business_label', [])
                if business_labels:
                    first_business_label = business_labels[0]
                    
    # --- Process Flows (Find Max Turn Flow) ---
    flows = span_flow_data.get('flows', [])
    max_flow = None

    for flow in flows:
        if isinstance(flow, dict) and flow:
            flow_data = list(flow.items())[0][1] 
            turn_count = len(flow_data.get('turn_idx', []))
            
            if turn_count > (max_flow.get('turn_count') if max_flow else -1):
                max_flow = flow_data
                max_flow['turn_count'] = turn_count # Temporarily store count for comparison

    # CHANGE: Store the max flow sequence as a list of lists/sequences
    all_flow_sequences = []
    flow_entities = defaultdict(lambda: defaultdict(list))

    if max_flow:
        # Extract flow turns in the order they appear in turn_idx (original order)
        flow_turn_ids = max_flow.get('turn_idx', [])
        flow_sequence = [
            labels_data.get(turn_id, {}).get('turn', '')
            for turn_id in flow_turn_ids
        ]
        all_flow_sequences.append(flow_sequence) # Append the sequence as a single item
        
        # Extract and aggregate flow entities
        entities = max_flow['label'].get('entity', {})
        for entity_type, entity_map in entities.items():
            for value, ids in entity_map.items():
                flow_entities[entity_type][value].extend(ids)
                
    # --- Final Aggregation for the Row ---
    domain_key = metadata.get('domain', 'UNKNOWN_DOMAIN')
    
    # Merge span and flow entities (IDs are deduplicated later in the aggregation loop)
    for entity_type, entity_map in flow_entities.items():
        for value, ids in entity_map.items():
            span_entities[entity_type][value].extend(ids)
            
    # Return lists of lists (sequences)
    return domain_key, first_business_label, all_span_sequences, all_flow_sequences, span_entities

# --- 2. Main Aggregation Function ---

def aggregate_data(df):
    """
    Iterates through the DataFrame and aggregates results into a single dictionary.
    Turns are aggregated as lists of sequences (lists of lists).
    """
    # Structure: [Domain][Business_Label] -> {'span': [list of sequences], 'flow': [list of sequences], 'entities': {}}
    final_aggregated_output = defaultdict(lambda: defaultdict(lambda: {
        'span': [], 
        'flow': [],
        'entities': defaultdict(lambda: defaultdict(set)) 
    }))
    
    total_rows = len(df)
    print(f"Starting processing of {total_rows} rows...")

    for index, row in df.iterrows():
        print(f"Processing row: {index + 1} / {total_rows}")
        
        # Sequences are lists of lists (sequences), entities is a defaultdict of sets
        domain, label, span_sequences, flow_sequences, entities = extract_turns_and_entities(row)
        
        if domain and label:
            
            # 1. Aggregate Turns: Append the turn sequences (which are lists)
            final_aggregated_output[domain][label]['span'].extend(span_sequences)
            final_aggregated_output[domain][label]['flow'].extend(flow_sequences)
            
            # 2. Aggregate Entities (Merge and deduplicate turn IDs using sets)
            agg_entities = final_aggregated_output[domain][label]['entities']
            
            for entity_type, entity_map in entities.items():
                for value, ids in entity_map.items():
                    agg_entities[entity_type][value].update(ids)

    # --- Final Structure Conversion and Cleanup ---
    output_dict = {}
    for domain, labels in final_aggregated_output.items():
        output_dict[domain] = {}
        for label, data in labels.items():
            
            # Convert entity sets back to unique, numerically sorted lists
            entity_dict = {}
            for entity_type, entity_map in data['entities'].items():
                entity_dict[entity_type] = {}
                for value, id_set in entity_map.items():
                    # Sort IDs numerically after converting back to list
                    entity_dict[entity_type][value] = sorted(list(id_set), key=int)
            
            output_dict[domain][label] = {
                # Turns are already preserved as sequences (list of lists of strings)
                'span': data['span'],
                'flow': data['flow'],
                'entities': entity_dict
            }

    return output_dict

# --- 3. Final Execution ---

# Load the actual CSV file
try:
    df = pd.read_csv('alphaBetaGamma\src\simulated_query_system\output_corrected_domain.csv') 
except FileNotFoundError:
    print("Error: 'output_corrected_domain.csv' not found. Please ensure the file is in the script directory.")
    exit()

# Run the aggregation
final_output_data = aggregate_data(df)

# Save the final JSON to a file
output_filename = 'aggregated_output.json'
try:
    with open(output_filename, 'w') as f:
        json.dump(final_output_data, f, indent=4)
    print(f"\n✅ Processing complete. Aggregated data saved to {output_filename}")
except Exception as e:
    print(f"\nError saving file: {e}")