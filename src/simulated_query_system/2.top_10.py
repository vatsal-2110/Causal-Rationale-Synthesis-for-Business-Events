import json
from collections import defaultdict

def extract_top_sequences(input_filename='aggregated_output.json', output_filename='top_10_sequences.json', top_n=10):
    """
    Loads aggregated data, filters the 'span' and 'flow' sequences to keep only 
    the top N longest sequences for each business label within each domain, 
    and saves the result to a new JSON file.
    """
    try:
        # 1. Load the aggregated JSON data
        with open(input_filename, 'r') as f:
            data = json.load(f)
            
    except FileNotFoundError:
        print(f"Error: The input file '{input_filename}' was not found. Please run the aggregation script first.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{input_filename}'.")
        return

    # Structure for the new filtered output
    filtered_output = defaultdict(lambda: defaultdict(dict))
    
    print(f"Starting extraction of top {top_n} sequences...")

    # 2. Iterate through domains and labels
    for domain, labels in data.items():
        for label, content in labels.items():
            
            # Initialize the structure for the current label
            filtered_data = {
                'span': [],
                'flow': [],
                # 'entities': content.get('entities', {}) # Keep entities as is
            }
            
            # --- 3. Filter 'span' sequences ---
            span_sequences = content.get('span', [])
            # Sort by length (descending) and take the top N
            # key=len ensures sorting is based on the number of turns in the sequence
            sorted_span = sorted(span_sequences, key=len, reverse=True)[:top_n]
            filtered_data['span'] = sorted_span
            
            # --- 4. Filter 'flow' sequences ---
            flow_sequences = content.get('flow', [])
            # Sort by length (descending) and take the top N
            sorted_flow = sorted(flow_sequences, key=len, reverse=True)[:top_n]
            filtered_data['flow'] = sorted_flow

            # Store the filtered result
            filtered_output[domain][label] = filtered_data

    # 5. Save the final JSON to a file
    try:
        with open(output_filename, 'w') as f:
            # Use regular dictionary conversion for clean output
            json.dump(dict(filtered_output), f, indent=4)
        print(f"\n✅ Processing complete. Top {top_n} sequences saved to {output_filename}")
    except Exception as e:
        print(f"\nError saving file: {e}")

# Run the extraction process
extract_top_sequences()