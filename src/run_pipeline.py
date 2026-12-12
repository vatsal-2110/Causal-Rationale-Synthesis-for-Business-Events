from pipeline_modules import run_pipeline
from pipeline_dataset import run_pipeline_dataset
from evaluation.utils_metrics import follow_up_connection_score
from module_5.memory import SessionMemory
import json
import uuid
import logging
import time
from datetime import datetime
from pathlib import Path
from config import *
import pandas as pd

DEFAULT_IN_EVAL = "data/queries_simulated.csv"
DEFAULT_OUT_EVAL = "data/eval/out_eval.csv"

# Set up logger
def setup_logger(log_file: str = None):
    """Set up logger with file and console handlers"""
    logger = logging.getLogger('pipeline')
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger

# Initialize logger
logger = setup_logger()

def run_pipeline_with_session():
    """
    Run pipeline with session memory that persists plans across queries.
    """
    session_memory = SessionMemory()
    queries = [
        "Why are my gold customers complaining about late deliveries and what are the reasons for delivery to a wrong address broken out by percentage?",
        "What are the top issues related to refunds?",
        "Tell me about payment issues"
    ]
    
    for i, query in enumerate(queries, 1):
        logger.info("\n" + "=" * 80)
        logger.info(f"Query {i}: {query}")
        logger.info("=" * 80)
        state_memory_json = session_memory.get_state_json()
        
        start_time = time.time()
        result = run_pipeline(
            query=query,
            state_memory_json=state_memory_json,
            csv_file=DEFAULT_CSV_FILE,
            model_name=DEFAULT_MODEL_NAME,
            device=DEFAULT_DEVICE,
            output_file=f"data/output/pipeline_output_query_{i}.json"
        )
        total_time = time.time() - start_time
        logger.info(f"Total pipeline execution time: {total_time:.2f} seconds")
        
        if result.get('module_6_output'):
            session_memory.add_query_plan(
                query=query,
                plan=result['module_6_output']
            )
            logger.info(f"✓ Plan stored in session memory (Total plans: {len(session_memory)})")
        
        logger.info(f"\nModule 9 (Final Answer):")
        logger.info(result.get('module_9_output', 'No answer generated'))
        logger.info("\n" + "-" * 80)
    
    logger.info("\n" + "=" * 80)
    logger.info("Session Memory Summary")
    logger.info("=" * 80)
    logger.info(f"Total queries processed: {len(session_memory)}")
    logger.info(f"\nSession Memory JSON (for reference):")
    logger.info(session_memory.get_state_json())


def run_interactive_pipeline():
    """
    Run pipeline interactively - ask for queries one at a time.
    """
    session_memory = SessionMemory()
    
    
    query_count = 0
    while True:
        query = input(f"Query {query_count + 1}: ").strip()
        
        if query.lower() in ['exit', 'quit', '']:
            break
        
        query_count += 1
        
        # Get current state memory
        state_memory_json = session_memory.get_state_json()
        
        # Run pipeline
        start_time = time.time()
        result = run_pipeline(
            query=query,
            state_memory_json=state_memory_json,
            csv_file=DEFAULT_CSV_FILE,
            model_name=DEFAULT_MODEL_NAME,
            device=DEFAULT_DEVICE,
            output_file=f"data/output/pipeline_output_query_{query_count}.json"
        )
        total_time = time.time() - start_time
        
        # Store plan
        if result.get('module_6_output'):
            session_memory.add_query_plan(query=query, plan=result['module_6_output'])
        


def run_single_query_example():
    """
    Example 1: Basic usage with a single query (original example).
    """
    # Your query
    query = "Why are my gold customers complaining about late deliveries "
    
    # Optional: State memory (past queries/plans as JSON string)
    state_memory_json = ""  # Can be populated with past conversation history
    
    random_string = str(uuid.uuid4())
    # Run the pipeline
    start_time = time.time()
    result = run_pipeline(
        query=query,
        state_memory_json=state_memory_json,
        csv_file=DEFAULT_CSV_FILE,
        model_name=DEFAULT_MODEL_NAME,  # or "gpt-4", "gpt-4-turbo", etc.
        device=DEFAULT_DEVICE,  # Change to "cuda" if you have GPU available
        output_file=f"data/output/pipeline_output_{random_string}.json"  # Optional: save results to file
    )
    total_time = time.time() - start_time
    logger.info(f"Total pipeline execution time: {total_time:.2f} seconds")
    
    # Access results
    logger.info("\n" + "=" * 80)
    logger.info("Pipeline Results Summary")
    logger.info("=" * 80)
    
    logger.info(f"\nQuery: {result.get('query')}")
    logger.info(f"\nModule 6 (Planner) Output:")
    logger.info(json.dumps(result.get('module_6_output', {}), indent=2))
    
    logger.info(f"\nModule 7 Filter Output:")
    filter_output = result.get('module_7_filter_output', {})
    logger.info(f"  Filtered IDs per hop: {len(filter_output.get('filter_output', {}))} hops")
    
    logger.info(f"\nModule 7 Retrieval Output:")
    retrieval_output = result.get('module_7_retrieval_output', [])
    logger.info(f"  Retrieved {len(retrieval_output)} chunks")
    for i, chunk in enumerate(retrieval_output[:3], 1):  # Show first 3
        logger.info(f"    Chunk {i}: ID={chunk.get('id')}, Score={chunk.get('score', 0):.4f}")
    
    logger.info(f"\nModule 8 (Analytics) Output:")
    analytics = result.get('module_8_output', {})
    if 'category_vector_percentages' in analytics:
        logger.info(f"  Category Vector Percentages: {analytics['category_vector_percentages']}")
    if 'relevancy_scores' in analytics:
        logger.info(f"  Relevancy Scores: {analytics['relevancy_scores']}")
    
    logger.info(f"\nModule 9 (Final Answer):")
    logger.info(result.get('module_9_output', 'No answer generated'))

def run_single_query_dataset(input_csv: str = DEFAULT_IN_EVAL,output_csv: str = DEFAULT_OUT_EVAL):
    df=pd.read_csv(input_csv)

    for idx, row in df.iterrows():
        query=row['primary_query']
        logger.info("\n" + "=" * 80)
        logger.info(f"Processing row {idx + 1}: {query}")
        logger.info("=" * 80)
        start_time = time.time()
        result = run_pipeline_dataset(
            query=query,
            state_memory_json="",
            csv_file=DEFAULT_CSV_FILE,
            model_name=DEFAULT_MODEL_NAME,
            device=DEFAULT_DEVICE,
            output_file=f"data/output/pipeline_output_eval_{idx + 1}.json"
        )
        total_time = time.time() - start_time
        logger.info(f"Total pipeline execution time: {total_time:.2f} seconds")
        df.at[idx, 'answer'] = result.get('module_9_output', None)

        metrics= result.get("module_10_metrics_output", {})

        df.at[idx, 'causal_alignment_score'] = metrics.get('causal_alignment_score', None)
        df.at[idx, 'faithfulness_score'] = metrics.get('faithfulness_score', None)
        df.at[idx, 'evidence_match_score'] = metrics.get('evidence_match_score', None)
        df.at[idx, 'semantic_relevance_score'] = metrics.get('semantic_relevance_score', None)
        df.at[idx, 'response_time'] = metrics.get('response_time', None)
        df.at[idx, 'groundedness_score'] = metrics.get('groundedness_score', None)
        df.at[idx, 'response_accuracy'] = metrics.get('response_accuracy', None)
        df.at[idx, 'response_completeness'] = metrics.get('response_completeness', None)
        df.at[idx, 'error_rate'] = metrics.get('error_rate', None)
        df.at[idx, 'multi_hop_handling_accuracy'] = metrics.get('multi_hop_handling_accuracy', None)
        df.at[idx, 'out_of_scope_handling_accuracy'] = metrics.get('out_of_scope_handling_accuracy', None)
        
        state_memory_json= result.get('module_6_output', None)

        followup_query = row.get('followup_query', None)
        result_followup =run_pipeline_dataset(
            query=followup_query,
            state_memory_json=state_memory_json,
            csv_file=DEFAULT_CSV_FILE,
            model_name=DEFAULT_MODEL_NAME,
            device=DEFAULT_DEVICE,
            output_file=f"data/output/pipeline_output_eval_followup_{idx + 1}.json"
        )
        df.at[idx, 'answer_followup'] = result_followup.get('module_9_output', None)

        df.at[idx, 'causal_alignment_score_followup'] = metrics.get('causal_alignment_score', None)
        df.at[idx, 'faithfulness_score_followup'] = metrics.get('faithfulness_score', None)
        df.at[idx, 'evidence_match_score_followup'] = metrics.get('evidence_match_score', None)
        df.at[idx, 'semantic_relevance_score_followup'] = metrics.get('semantic_relevance_score', None)
        df.at[idx, 'response_time_followup'] = metrics.get('response_time', None)
        df.at[idx, 'groundedness_score_followup'] = metrics.get('groundedness_score', None)
        df.at[idx, 'response_accuracy_followup'] = metrics.get('response_accuracy', None)
        df.at[idx, 'response_completeness_followup'] = metrics.get('response_completeness', None)
        df.at[idx, 'error_rate_followup'] = metrics.get('error_rate', None)
        df.at[idx, 'multi_hop_handling_accuracy_followup'] = metrics.get('multi_hop_handling_accuracy', None)
        df.at[idx, 'out_of_scope_handling_accuracy_followup'] = metrics.get('out_of_scope_handling_accuracy', None)

        follow_up_connection_score_value = follow_up_connection_score(
            query=query,
            answer= result.get('module_9_output', None),
            follow_query=followup_query,
            follow_answer= result_followup.get('module_9_output', None),
            relation=row.get('relation', None))
        print(f"Follow-Up Connection Score: {follow_up_connection_score_value}")

        df.at[idx, 'follow_up_connection_score_followup'] = follow_up_connection_score_value

        df.to_csv(output_csv, index=False)
        logger.info(f"Intermediate results saved to {output_csv}")
        logger.info(f"idx/n:{idx}/{len(df)}")

if __name__ == "__main__":
    # Choose one of the following:
    
    ## TESTING THE PIPELINE
    # Option 1: Run with predefined queries (with session memory)
    # run_pipeline_with_session()
    # Option 3: Run single query example (original, no session memory)
    # run_single_query_example()


    ##TESTING THE INTERACTIVE PIPELINE
    # Option 2: Run interactively (with session memory)

    run_single_query_dataset()

