from pipeline_modules import run_pipeline
from pipeline_dataset import run_pipeline_dataset
from evaluation.utils_metrics import follow_up_connection_score
from module_5.memory import SessionMemory
import logging
import time
from datetime import datetime
from pathlib import Path
from config import *
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

DEFAULT_IN_EVAL = "data/queries_simulated.csv"
DEFAULT_OUT_EVAL = "data/eval/out_eval.csv"

def setup_logger(log_file: str = None):
    logger = logging.getLogger('pipeline')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    return logger

logger = setup_logger()

def process_single_row(idx, row, output_csv, csv_lock):
    """Process a single row from the dataframe. This function is designed to run in a thread."""
    query = row['primary_query']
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
    
    metrics = result.get("module_10_metrics_output", {})
    state_memory_json = result.get('module_6_output', None)
    
    followup_query = row.get('followup_query', None)
    result_followup = run_pipeline_dataset(
        query=followup_query,
        state_memory_json=state_memory_json,
        csv_file=DEFAULT_CSV_FILE,
        model_name=DEFAULT_MODEL_NAME,
        device=DEFAULT_DEVICE,
        output_file=f"data/output/pipeline_output_eval_followup_{idx + 1}.json"
    )
    
    metrics_followup = result_followup.get("module_10_metrics_output", {})
    
    follow_up_connection_score_value = follow_up_connection_score(
        query=query,
        answer=result.get('module_9_output', None),
        follow_query=followup_query,
        follow_answer=result_followup.get('module_9_output', None),
        relation=row.get('relation', None)
    )
    logger.info(f"Follow-Up Connection Score: {follow_up_connection_score_value}")
    
    # Return all results as a dictionary
    return {
        'idx': idx,
        'answer': result.get('module_9_output', None),
        'causal_alignment_score': metrics.get('causal_alignment_score', None),
        'faithfulness_score': metrics.get('faithfulness_score', None),
        'evidence_match_score': metrics.get('evidence_match_score', None),
        'semantic_relevance_score': metrics.get('semantic_relevance_score', None),
        'response_time': metrics.get('response_time', None),
        'groundedness_score': metrics.get('groundedness_score', None),
        'response_accuracy': metrics.get('response_accuracy', None),
        'response_completeness': metrics.get('response_completeness', None),
        'error_rate': metrics.get('error_rate', None),
        'multi_hop_handling_accuracy': metrics.get('multi_hop_handling_accuracy', None),
        'out_of_scope_handling_accuracy': metrics.get('out_of_scope_handling_accuracy', None),
        'answer_followup': result_followup.get('module_9_output', None),
        'causal_alignment_score_followup': metrics_followup.get('causal_alignment_score', None),
        'faithfulness_score_followup': metrics_followup.get('faithfulness_score', None),
        'evidence_match_score_followup': metrics_followup.get('evidence_match_score', None),
        'semantic_relevance_score_followup': metrics_followup.get('semantic_relevance_score', None),
        'response_time_followup': metrics_followup.get('response_time', None),
        'groundedness_score_followup': metrics_followup.get('groundedness_score', None),
        'response_accuracy_followup': metrics_followup.get('response_accuracy', None),
        'response_completeness_followup': metrics_followup.get('response_completeness', None),
        'error_rate_followup': metrics_followup.get('error_rate', None),
        'multi_hop_handling_accuracy_followup': metrics_followup.get('multi_hop_handling_accuracy', None),
        'out_of_scope_handling_accuracy_followup': metrics_followup.get('out_of_scope_handling_accuracy', None),
        'follow_up_connection_score_followup': follow_up_connection_score_value
    }

def run_single_query_dataset(input_csv: str = DEFAULT_IN_EVAL, output_csv: str = DEFAULT_OUT_EVAL, workers: int = 20):
    df = pd.read_csv(input_csv)
    csv_lock = threading.Lock()
    
    # Process rows in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Submit all tasks
        future_to_idx = {
            executor.submit(process_single_row, idx, row, output_csv, csv_lock): idx 
            for idx, row in df.iterrows()
        }
        
        # Process results as they complete
        completed = 0
        for future in as_completed(future_to_idx):
            try:
                result = future.result()
                idx = result['idx']
                
                # Update dataframe with results
                df.at[idx, 'answer'] = result['answer']
                df.at[idx, 'causal_alignment_score'] = result['causal_alignment_score']
                df.at[idx, 'faithfulness_score'] = result['faithfulness_score']
                df.at[idx, 'evidence_match_score'] = result['evidence_match_score']
                df.at[idx, 'semantic_relevance_score'] = result['semantic_relevance_score']
                df.at[idx, 'response_time'] = result['response_time']
                df.at[idx, 'groundedness_score'] = result['groundedness_score']
                df.at[idx, 'response_accuracy'] = result['response_accuracy']
                df.at[idx, 'response_completeness'] = result['response_completeness']
                df.at[idx, 'error_rate'] = result['error_rate']
                df.at[idx, 'multi_hop_handling_accuracy'] = result['multi_hop_handling_accuracy']
                df.at[idx, 'out_of_scope_handling_accuracy'] = result['out_of_scope_handling_accuracy']
                df.at[idx, 'answer_followup'] = result['answer_followup']
                df.at[idx, 'causal_alignment_score_followup'] = result['causal_alignment_score_followup']
                df.at[idx, 'faithfulness_score_followup'] = result['faithfulness_score_followup']
                df.at[idx, 'evidence_match_score_followup'] = result['evidence_match_score_followup']
                df.at[idx, 'semantic_relevance_score_followup'] = result['semantic_relevance_score_followup']
                df.at[idx, 'response_time_followup'] = result['response_time_followup']
                df.at[idx, 'groundedness_score_followup'] = result['groundedness_score_followup']
                df.at[idx, 'response_accuracy_followup'] = result['response_accuracy_followup']
                df.at[idx, 'response_completeness_followup'] = result['response_completeness_followup']
                df.at[idx, 'error_rate_followup'] = result['error_rate_followup']
                df.at[idx, 'multi_hop_handling_accuracy_followup'] = result['multi_hop_handling_accuracy_followup']
                df.at[idx, 'out_of_scope_handling_accuracy_followup'] = result['out_of_scope_handling_accuracy_followup']
                df.at[idx, 'follow_up_connection_score_followup'] = result['follow_up_connection_score_followup']
                
                # Thread-safe CSV saving
                with csv_lock:
                    df.to_csv(output_csv, index=False)
                    completed += 1
                    logger.info(f"Intermediate results saved to {output_csv}")
                    logger.info(f"Completed: {completed}/{len(df)}")
                    
            except Exception as e:
                idx = future_to_idx[future]
                logger.error(f"Error processing row {idx + 1}: {str(e)}", exc_info=True)

if __name__ == "__main__":
    run_single_query_dataset()
