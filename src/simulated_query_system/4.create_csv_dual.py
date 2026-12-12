import pandas as pd
import json

def process_multi_domain_queries_to_csv(filename="generated_queries_all_domains_dual.json", csv_filename='queries_dual.csv'):
    """
    Loads JSON data containing multiple domains, extracts all queries with 
    new primary/follow-up fields, derives the domain name, and saves 
    everything to a single CSV file.
    """
    
    # 1. Load the JSON data from the local file
    try:
        with open(filename, 'r') as file:
            data = json.load(file)
    except FileNotFoundError:
        print(f"❌ Error: The file '{filename}' was not found. Make sure it's in the same directory as this script.")
        return
    except json.JSONDecodeError as e:
        print(f"❌ Error decoding JSON in the file: {e}")
        return
    
    if not isinstance(data, dict):
        print("❌ Error: JSON root element is not a dictionary.")
        return

    # 2. Iterate through all Top-Level Domain Blocks
    all_formatted_queries = []
    processed_domains = []

    for outer_key, domain_data in data.items():
        
        # Determine the Domain Name
        if outer_key.startswith("AGGREGATED_"):
            DOMAIN = outer_key.replace("AGGREGATED_", "")
        elif outer_key == "queries":
            # Assuming this block corresponds to a generic domain (e.g., Retail)
            DOMAIN = "Retail" 
        else:
            continue
            
        # Get the list of queries, handling the two different nested structures
        if DOMAIN == "Retail":
            queries = domain_data
        else:
            try:
                queries = domain_data['queries']
            except KeyError:
                print(f"⚠️ Warning: 'queries' key not found under '{outer_key}'. Skipping.")
                continue
        
        # 3. Process and Format each Query within the Domain
        valid_query_count = 0
        
        for item in queries:
            
            # 💡 Robustness check: Ensure item is a dictionary
            if not isinstance(item, dict):
                print(f"⚠️ Warning: Skipped invalid item (expected dict, got {type(item).__name__}) in **{DOMAIN}** domain.")
                continue 

            # Extract new fields
            query_id = item.get('id')
            primary_query = item.get('primary_query')
            primary_category = item.get('primary_category')
            followup_query = item.get('followUp_query')
            followup_category = item.get('followup_category')
            difficulty = item.get('difficulty')
            
            # 💡 New Logic for 'relation' field: 
            # Since the inner 'Relation' block is gone, and this is clearly a primary/follow-up pair,
            # we set a logical relationship status. We use 'paired' to signify this structure.
            relation = item.get('relation')
            
            # If the new structure is nested under a legacy 'Relation' key (less common, but safe to check)
            if 'Relation' in item and item['Relation'].get('type'):
                 relation_data = item['Relation']
                 if relation_data.get('type') == "mutually_exclusive" or relation_data.get('Relation_query_id') == "NA":
                    relation = relation_data.get('type')
                 else:
                    relation = f"{relation_data.get('type')} ({relation_data.get('Relation_query_id')})"

            # Append the new row dictionary
            all_formatted_queries.append({
                'query_id': query_id,
                'primary_query': primary_query,
                'primary_category': primary_category,
                'followup_query': followup_query,
                'followup_category': followup_category,
                'relation': relation,
                'difficulty': difficulty,
                'domain': DOMAIN
            })
            valid_query_count += 1
            
        print(f"✅ Extracted {valid_query_count} queries for domain: **{DOMAIN}**")
        processed_domains.append(DOMAIN)

    # 4. Create the DataFrame and save to CSV
    if not all_formatted_queries:
        print("\n❌ No queries were successfully extracted from the JSON file.")
        return
        
    df = pd.DataFrame(all_formatted_queries)
    
    try:
        df.to_csv(csv_filename, index=False)
        print(f"\n🎉 Success! Processed a total of {len(df)} queries across {len(processed_domains)} domains.")
        print(f"✅ Saved all combined data to '{csv_filename}'.")
        print("\n**First 10 rows of the generated data:**")
        print(df.head(10).to_markdown(index=False))
    except Exception as e:
        print(f"❌ Error saving CSV file: {e}")


# --- EXECUTION ---
if __name__ == "__main__":
    process_multi_domain_queries_to_csv()