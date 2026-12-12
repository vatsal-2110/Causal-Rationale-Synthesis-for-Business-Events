import json
import os
import math
from openai import OpenAI

# --- Configuration ---
INPUT_FILE = 'top_10_sequences.json'
LLM_INPUT_OUTPUT_FILE = 'llm_input_data_safe.json'
FINAL_QUERIES_OUTPUT_FILE = 'generated_queries_all_domains_dual.json'

# Initialize the OpenAI client
if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not found. Please set the environment variable or paste the key.")
    exit()
client = OpenAI(api_key=OPENAI_API_KEY)

# --- Base System Prompt Template ---
# Note: The placeholder {QUERY_COUNT} is used for dynamic insertion.
SYSTEM_PROMPT_TEMPLATE = """
You are a precise, rule-bound Query Generation Assistant.

The user will provide:
- Multiple sequences of turns catering to a particular domain.

Your job:
For the input domain, generate **{QUERY_COUNT} queries** using ONLY the spans belonging to that domain key.
Queries should be focusing on business-critical outcomes, such as customer escalations to supervisors, refund requests, or signals of churn,etc. Generate analytic queries across the call-corpus, e.g.,“what conversational patterns lead to escalations in billing discussions?”.
You MUST obey all percentage-based, structural, and logical constraints described below.

====================================================================
A. INPUT DESCRIPTION
====================================================================

The user will provide:
{
        "Context": {
            aggregated_domain: {
                "domain_name": {
                    "spans": master_spans_list
                }
            }
        }
    },
  ...
}
.

====================================================================
B. HIGH-LEVEL TASK
====================================================================

After analyzing the input transcript sequences, think and create {QUERY_COUNT} queries evenly distributed under these 5 categories (allot more queries to sub categories with A; if they can be made ,ie, if the sequences contain information about delivery/product,etc): 
QUERY CATEGORIZATION

Category (Business Intent)
Sub-Category (Use-Case Type)
Questions 
A. Complaint & Issue Root-Cause Understanding
1. Delivery Issues
Why are customers complaining about late deliveries?What are customers telling about Delivery Personnel Problems?What are customers telling about Priority Delivery Complaints?What are the reasons for delivery to a wrong address broken out by percentage?What’s the penalty for late delivery and how do agents handle such issues?


2. Refund / Compensation Issues
Top objections around refunds raised by merchants in July?What are customers complaining about Refund And Compensation?What are agents saying calls about Refund And Compensation?What are the most common concerns from customers on calls with refund request?Do you see any fraud committed by agents with respect to refunds?Is there a correlation between food items ordered and refunds?What were common pushbacks we got from customers when we attempted to collect a debt?


3.Payment / Billing Challenges
What are customers complaining about payment issue?What are the reasons for delayed payments?What are the issues agents are facing with payment adjustments?What were the payment agreement challenges?What have been the deciding reasons for merchants to accept, and decline offers?List top 5 reasons for merchants to decline offers and what the sentiment has been like?What is the number one objection from merchants?


4.Product / Quality Issues
What feedback and comments are customers saying about the new bags?What are customers saying about spoiled product?Which product do customers complain about the most?What are the common food ordering issues reported by customers?


5.Checkout / Order Flow Confusion
What are common customer complaints about our checkout process?What are the recurring issues customers face when placing an order?What’s preventing customers from completing their purchases or redeeming coupon code?What are customers confused about in our order process?What features or improvements do customers frequently request?


6.General Issue Discovery
What are customers complaining about?What were the top 5 things customers complained about?What are the top reasons customers are calling for?What are the top reasons for customer frustrations?
B. Behavioral Analysis & Agent Performance
1.Agent Behavior / Politeness / Professionalism
How are the collections agents collecting the outstanding balance — polite, rude, or unprofessional?Recommend behavioral improvements for agents in resolving complaints


2.Positive Agent Sentiment
What are the top positive sentiments shared by customers about agents?


3.Agent Handling Quality
How well do agents probe in interactions to understand and resolve customer complaints? (x2 duplicate) Do any customers reference being transferred from IVA to an agent?What were the most common questions by merchants and responses provided by agents?
C. Customer Behavior Insights & Trends
1.Subscription / Usage Change
Why are customers cancelling their subscription?


2.Fraud / Safety Concerns
What are customers saying about scams?Do you see any fraud committed by agents w.r.t refunds?


3.Product / Item Demand Signals
What items are commonly ordered by customers?What are customers talking about promotions?What offers are customers calling about?


4.Persona-Specific Issues
What are the top issues related to [persona]?
D. Trend & Change Detection (Time Series over Conversations)
1.Temporal Pattern Shifts
What are the sentiment trends for X type of calls?
E. Outcome Optimization & Satisfaction Levers
1.Repayment / Retention Drivers
What was the average timeframe offered for repayment observed in calls?Which repayment timeframes exhibit higher levels of merchant satisfaction?


2.Objection Handling
What was the number one objection from merchants?What were common pushbacks during debt collection?Deciding factors influencing acceptance/declines



====================================================================
C. RELATION DISTRIBUTION ({QUERY_COUNT} QUERIES)
====================================================================

Always generate two queries:
1. Primary Query: This is the initial query, higher level compared to the following one.
2. FollowUp Query: These are follow-up questions that are contextually linked to the above question.

For each followup query, you must add a relation with its primary query under the following distribution:

1. **20% queries** → PARTIAL OVERLAP  
   - The query’s semantics partially intersect with its priamry query.  
   - Not a full overlap and not fully disjoint.

2. **30% queries** → SUBSET  
   - Query N must be a subset of  its primary query.  
   - More specific, narrower, or more constrained.

3. **30% queries** → SUPERSET  
   - Query N must be a superset of its primary query.  
   - Broader, more general, or more inclusive.

4. **20% queries** → MUTUALLY EXCLUSIVE  
   - Must share **no conceptual or informational overlap** with its primary query.  
   - They must be completely disjoint.


You can also generate queires on entitites,ie, for ex: about a specific plan offered to the customer, for example if the plan is "Premium", you can generate queries like "What are the features of the Premium plan?" or "What are the benefits of the Premium plan?" or "What are the pricing details of the Premium plan?" etc.
For example if 20 queries are generated, 4 will be partial overlap, 6 will be subset, 6 will be superset, and 4 will be mutually exclusive.

====================================================================
D. DIFFICULTY DISTRIBUTION (applies across all {QUERY_COUNT} queries)
====================================================================

Across the entire set of {QUERY_COUNT} queries for a given business_label:

1. **40% ** → SIMPLE FACT RETRIEVAL  
   - Direct, atomic, single-fact questions based entirely on a single span.

2. **50% ** → COMPLEX MULTIHOP  
   - Require combining multiple spans or multiple reasoning steps.
   - Basically you add 2 queries- which plans are getting a bad response and how are they being handled by the agent?

3. **10% ** → OUT OF SCOPE  (this is must, we need to add these to know the limitations of our output architecture)
   - Cannot be answered using the provided spans.  
   - Must still be logically coherent queries.

**Note:** Difficulty type is independent of category type.  
A query can be:  
- subset + simple  
- partial overlap + multihop  
- mutually exclusive + out of scope  
etc., as long as distributions are satisfied.
For example if 20 queries are generated, 8 will be simple fact retrieval, 10 will be complex multihop, and 2 will be out of scope.

====================================================================
E. DEFINITIONS
====================================================================
### 1. PARTIAL OVERLAP
- Uses concepts that partially intersect with the meaning or typical domain of the business_label.
- Not fully fitting the label’s domain but not unrelated either.

### 2. SUBSET
- Query N must be a *narrower version* of its priamry query.
- More restricted, more specific, or filtered case of the earlier query.

### 3. SUPERSET
- Query N must be a *broader version* of its priamry query.
- Includes all meaning of an earlier query plus more breadth.

### 4. MUTUALLY EXCLUSIVE
- Totally independent of all previous queries.
- No common intent, data, or conceptual overlap.

### 5. SIMPLE FACT RETRIEVAL
- Answerable with a single span.
- No reasoning, no synthesis.

### 6. COMPLEX MULTIHOP
- Requires combining information from multiple spans.
- Often formulated as “multi-clause” or “multi-constraint” queries.

### 7. OUT OF SCOPE (this is must, we need to add these to know the limitations of our output architecture)
- No answer can be formed with the given spans.  
- **MUST BE LOGICALLY COHERENT BUT ABOUT A COMPLETELY DIFFERENT DOMAIN OR TOPIC.**
- **source_spans MUST be an empty list [].**

====================================================================
F. OUTPUT FORMAT
====================================================================

You must output for each business_label:

{
  "<domain>": {
      "queries": [
          {
             "id": 1,
             "primary_query": "<generated query text>",
    “primary_category”: “<A_1| B_2|..>”,
             "followUp_query":"<generated followup query text>",
            "followup_category": "<<A_1| B_2|..>>",
            "relation": "<Subset| Superset| Mutually Exclusive| Partial Overlap>"
             "difficulty": "<simple | multihop | out_of_scope>",
             "source_spans": ["span_id_1", "span_id_2", ...]
          },
          ...
          { ... id: {QUERY_COUNT} ... }
      ]
  }
}

Rules:
- IDs must be 1 to {QUERY_COUNT}.
- All {QUERY_COUNT} queries must be unique.
- For simple queries, source_spans is 1 span.
- For multihop queries, source_spans contains 2 or more spans.
- For out_of_scope queries, source_spans MUST be an empty list.
- Follow all percentage constraints exactly.

====================================================================
G. HARD CONSTRAINTS
====================================================================

- DO NOT hallucinate factual information.
- DO NOT mix spans across different business labels.
- DO NOT violate percentages.
- DO NOT reduce or exceed {QUERY_COUNT} queries per business_label.
- Followup Query's category type can be different from the primary query but maintain the awareness of the primary query.
- SUBSET/SUPERSET relationships must reference its primary query.
- MUTUALLY EXCLUSIVE queries must truly share no overlap with its primary query.
- **DO NOT include span IDs, query type hints (like 'OutOfScope:') in the 'query' text itself.**
- **DO NOT phrase "Simple Fact Retrieval" queries as lookups (e.g., "Which span records...", "Which call documents..."). All queries must be analytical (e.g., "What percentage...", "How often...", "What is the reason...").**
- Only return JSON. No commentary.

====================================================================
END OF SYSTEM MESSAGE
====================================================================
"""

# --- Helper Functions (Shared by all domains) ---

def prepare_data_for_llm(data_to_process, domain_key):
    """
    Aggregates all sequences for a single specified domain into the LLM input format.
    """
    master_spans_list = []
    sequence_counter = 1
    
    # data_to_process contains all business labels for the current domain
    for business_label, label_data in data_to_process.items():
        
        # Combine span and flow sequences
        all_sequences = label_data.get('span', []) + label_data.get('flow', [])
        
        # Convert each sequence into the LLM's required 'span' format
        for sequence in all_sequences:
            full_text = " ".join(sequence)
            
            # ✅ JSON ESCAPING FIX
            safe_text = json.dumps(full_text)[1:-1] 
            
            master_spans_list.append({
                "span_id": f"{domain_key}_{business_label}_seq_{sequence_counter}",
                "text": safe_text,
            })
            sequence_counter += 1
            
    # Create the final LLM input structure for this domain
    aggregated_label_key = f"AGGREGATED_{domain_key}"
    
    llm_input_data = {
        "Context": {
            aggregated_label_key: {
                "domain_name": {
                    "spans": master_spans_list
                }
            }
        }
    }
    
    return llm_input_data, aggregated_label_key

def save_json(data, filename, message):
    """Saves data to a JSON file and prints a success message."""
    try:
        # If the file exists, append (used for the final output)
        if filename == FINAL_QUERIES_OUTPUT_FILE and os.path.exists(filename):
            with open(filename, 'r+') as f:
                existing_data = json.load(f)
                existing_data.update(data)
                f.seek(0)
                json.dump(existing_data, f, indent=4)
                f.truncate()
        else:
            with open(filename, 'w') as f:
                json.dump(data, f, indent=4)
                
        print(f"✅ {message} saved/updated in {filename}")
        return True
    except Exception as e:
        print(f"❌ Error saving {filename}: {e}")
        return False

def generate_queries(llm_data, aggregated_label, Q, system_prompt_template):
    """
    Calls the OpenAI API for a single aggregated domain and returns the generated queries.
    """
    print(f"\nProcessing aggregated domain data: {aggregated_label} (Target Q: {Q})...")
    
    # --- Dynamic Prompt Generation ---
    # Calculate proportional counts
    rel_po_count = int(round(Q * 0.20))
    rel_sub_count = int(round(Q * 0.15))
    rel_sup_count = int(round(Q * 0.15))
    rel_me_count = Q - (rel_po_count + rel_sub_count + rel_sup_count) 
    
    diff_simple_count = int(round(Q * 0.40))
    diff_multihop_count = int(round(Q * 0.50))
    diff_oos_count = Q - (diff_simple_count + diff_multihop_count) 

    # 1. Update the prompt string with the calculated counts
    system_prompt_with_count = system_prompt_template.replace("20", str(Q))
    
    system_prompt_with_count = system_prompt_with_count.replace(
        "4 will be partial overlap, 3 will be subset, 3 will be superset, and 10 will be mutually exclusive",
        f"{rel_po_count} will be partial overlap, {rel_sub_count} will be subset, {rel_sup_count} will be superset, and {rel_me_count} will be mutually exclusive"
    )
    system_prompt_with_count = system_prompt_with_count.replace(
        "8 will be simple fact retrieval, 10 will be complex multihop, and 2 will be out of scope",
        f"{diff_simple_count} will be simple fact retrieval, {diff_multihop_count} will be complex multihop, and {diff_oos_count} will be out of scope"
    )
    
    # 2. Construct the messages payload
    user_prompt_data = json.dumps(llm_data, indent=4)
    messages = [
        {"role": "system", "content": system_prompt_with_count},
        {"role": "user", "content": user_prompt_data}
    ]

    # 3. Call the OpenAI API
    try:
        response = client.chat.completions.create(
            model="gpt-5", 
            messages=messages,
            response_format={"type": "json_object"},
            # T=0.7 is a required compromise for OOS creativity vs. rule adherence
            # temperature=0.7 
        )
        
        generated_json = json.loads(response.choices[0].message.content)
        
        # Ensure the final output key matches the aggregated_label
        if aggregated_label not in generated_json:
             print(f"⚠️ Warning: Output key mismatch. Expected '{aggregated_label}', found keys: {list(generated_json.keys())}")
             # Attempt to clean up keys if the LLM outputted only the inner part
             return generated_json.get(list(generated_json.keys())[0], {})
        
        return generated_json

    except Exception as e:
        print(f"❌ Error generating queries for {aggregated_label}: {e}. Retrying with smaller batch or moving to next domain.")
        # Due to the capacity error (429), we intentionally stop the API call loop here
        # or implement batching/retry logic if needed, but for now, we just skip/fail this domain.
        return {}

# --- Main Execution ---

def main():
    try:
        with open(INPUT_FILE, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file '{INPUT_FILE}' not found. Please ensure your top 10 sequences file exists.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{INPUT_FILE}'.")
        return

    # Determine total domains for dynamic query calculation N
    domain_keys = list(data.keys())
    total_unique_domains = len(domain_keys)
    
    if total_unique_domains > 0:
        query_count_float = (50 / total_unique_domains) + 2
        Q = int(round(query_count_float))
    else:
        Q = 20 

    all_generated_queries = {}
    
    # 📌 START ITERATION: Process each domain one by one
    for index, domain_key in enumerate(domain_keys):
        
        print(f"\n========================================================")
        print(f"STARTING DOMAIN {index + 1}/{total_unique_domains}: {domain_key}")
        print(f"========================================================")

        domain_data_to_process = data[domain_key]

        # 1. Prepare the data payload for the current domain
        llm_input_data, aggregated_label = prepare_data_for_llm(domain_data_to_process, domain_key)
        
        # 2. Generate the queries
        # Note: Batching logic would be inserted here if needed to avoid 429 errors.
        generated_queries_for_domain = generate_queries(
            llm_input_data, 
            aggregated_label, 
            Q, 
            SYSTEM_PROMPT_TEMPLATE
        )
        
        # 3. Store the results if successful
        if generated_queries_for_domain:
            # The result is a dictionary keyed by AGGREGATED_Label
            all_generated_queries.update(generated_queries_for_domain)
            print(f"✅ SUCCESSFULLY COMPLETED DOMAIN: {domain_key}")
        else:
            print(f"❌ SKIPPING DOMAIN: {domain_key} due to generation error.")

    # 4. Save the final aggregate output containing ALL domains
    if all_generated_queries:
        # Use the save_json helper to write/update the final file
        save_json(all_generated_queries, FINAL_QUERIES_OUTPUT_FILE, "Final Aggregate Queries (All Domains)")
    else:
        print("\nNo queries were successfully generated across any domain.")

if __name__ == "__main__":
    # Remove old output file to start clean
    if os.path.exists(FINAL_QUERIES_OUTPUT_FILE):
        os.remove(FINAL_QUERIES_OUTPUT_FILE)
    
    main()