"""
LangGraph Pipeline for Modules 6-10

This pipeline orchestrates the execution of:
- Module 6: Planner Agent (query planning)
- Module 7: Filter + Retrieval & Reranking
- Module 8: Analytics (category vector percentages, relevancy scores)
- Module 9: Final Answer Generation
- Module 10: Metrics Calculation (evaluation metrics)

Note: Module 5 (memory.py) is a separate module that manages session-based persistent memory.

Flow:
1. Start with query and optional state_memory_json
2. Module 6: Generate plan from query
3. Module 7 Filter: Filter spans/flows based on plan
4. Module 7 Retrieval: Retrieve and rerank filtered items from ChromaDB
5. Module 8: Calculate analytics (category vector percentages, relevancy scores)
6. Module 9: Generate final answer from retrieved chunks
7. Module 10: Calculate evaluation metrics (causal alignment, faithfulness, evidence match, semantic relevance, response time, groundedness)
"""
import json
import sys
import logging
import time
from typing import Any, Dict, TypedDict, Optional, List
from pathlib import Path
from langgraph.graph import StateGraph

# Set up logger
logger = logging.getLogger('pipeline')
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Add src directory to path for imports
current_dir = Path(__file__).parent
src_dir = current_dir if current_dir.name == "src" else current_dir / "src"
sys.path.insert(0, str(src_dir))

# Import module functions
from module_6.planner_agent import generate_plan
from module_7.filter import filter_plan
from module_7.retrival_and_reranking import retrieve_from_filter_output
from module_8.analytics import calculate_analytics
from module_9.generation import generate_from_retrieval_output

# Import metrics functions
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

# ---------- Configuration ----------
from config import *
# ---------- LangGraph State ----------
class PipelineState(TypedDict, total=False):
    """State that flows through the pipeline"""
    # Input
    query: str
    state_memory_json: str  # Optional: JSON string of past queries/plans
    
    # Module 6 output
    module_6_output: Dict[str, Any]  # Planner response
    
    # Module 7 filter output
    module_7_filter_output: Dict[str, Any]  # Filtered IDs per hop
    
    # Module 7 retrieval output
    module_7_retrieval_output: List[Dict[str, Any]]  # Retrieved chunks with scores
    
    # Module 8 output
    module_8_output: Dict[str, Any]  # Analytics (category vector percentages, relevancy scores)
    
    # Module 9 output
    module_9_output: str  # Final generated answer
    
    # Module 10 output (metrics)
    module_10_metrics_output: Dict[str, Any]  # Metrics scores
    
    # Configuration (can be overridden)
    csv_file: str
    chromadb_collection: str
    chromadb_path: str
    model_name: str
    device: str  # "cuda" or "cpu"
    
    # Internal tracking
    pipeline_start_time: float  # For calculating response time
    response_time: float  # Response time from Module 6 to Module 9


# ---------- Node Functions ----------
def module_6_node(state: PipelineState) -> Dict[str, Any]:
    """
    Module 6: Planner Agent
    Generates a plan from the query and state memory.
    """
    start_time = time.time()
    query = state.get("query", "")
    state_memory_json = state.get("state_memory_json", "")
    model_name = state.get("model_name", DEFAULT_MODEL_NAME)
    
    if not query:
        raise ValueError("Query is required for Module 6")
    
    logger.info(f"[Module 6] Starting - Generating plan for query: {query[:100]}...")
    
    planner_response = generate_plan(
        query=query,
        state_memory_json=state_memory_json,
        model_name=model_name
    )
    
    execution_time = time.time() - start_time
    logger.info(f"[Module 6] Completed in {execution_time:.2f} seconds")
    
    return {"module_6_output": planner_response}


def module_7_filter_node(state: PipelineState) -> Dict[str, Any]:
    """
    Module 7: Filter
    Filters spans and flows based on the planner response.
    """
    start_time = time.time()
    module_6_output = state.get("module_6_output")
    csv_file = state.get("csv_file", DEFAULT_CSV_FILE)
    
    if not module_6_output:
        raise ValueError("Module 6 output is required for Module 7 Filter")
    
    logger.info("[Module 7 Filter] Starting - Filtering spans and flows based on plan...")
    
    filter_result = filter_plan(
        query_json=module_6_output,
        csv_file=csv_file
    )
    
    execution_time = time.time() - start_time
    logger.info(f"[Module 7 Filter] Completed in {execution_time:.2f} seconds")
    
    return {"module_7_filter_output": filter_result}


def module_7_retrieval_node(state: PipelineState) -> Dict[str, Any]:
    """
    Module 7: Retrieval & Reranking
    Retrieves filtered items from ChromaDB and reranks them using MMR + CrossEncoder.
    """
    start_time = time.time()
    module_6_output = state.get("module_6_output")
    module_7_filter_output = state.get("module_7_filter_output")
    if not module_6_output or not module_7_filter_output:
        raise ValueError("Module 6 and Module 7 Filter outputs are required for Module 7 Retrieval")
    
    query = module_6_output.get("query", "")
    
    logger.info("[Module 7 Retrieval] Starting - Retrieving and reranking items from ChromaDB...")
    
    retrieval_results = retrieve_from_filter_output(
        query=query,
        module_7_filter_output=module_7_filter_output,
        embed_model_name=DEFAULT_EMBED_MODEL
    )
    
    execution_time = time.time() - start_time
    logger.info(f"[Module 7 Retrieval] Completed in {execution_time:.2f} seconds - Retrieved {len(retrieval_results)} chunks")
    
    return {"module_7_retrieval_output": retrieval_results.get("results"), "temporal_vectors": retrieval_results.get("temporal", {})}


def module_8_node(state: PipelineState) -> Dict[str, Any]:
    """
    Module 8: Analytics
    Calculates category vector percentages and relevancy scores.
    """
    start_time = time.time()
    module_7_filter_output = state.get("module_7_filter_output")
    module_7_retrieval_output = state.get("module_7_retrieval_output", [])
    module_9_output = state.get("module_9_output", "")
    csv_file = state.get("csv_file", DEFAULT_CSV_FILE)
    device = state.get("device", DEFAULT_DEVICE)

    if not module_7_filter_output:
        raise ValueError("Module 7 Filter output is required for Module 8")
    
    logger.info("[Module 8] Starting - Calculating analytics...")
    
    analytics_result = calculate_analytics(
        csv_path=csv_file,
        module_7_filter_output=module_7_filter_output,
        module_7_retrieval_output=module_7_retrieval_output,
        module_9_output=module_9_output,
        embed_model=DEFAULT_EMBED_MODEL,
        device=device
    )
    
    execution_time = time.time() - start_time
    logger.info(f"[Module 8] Completed in {execution_time:.2f} seconds")
    
    return {"module_8_output": analytics_result}


def module_9_node(state: PipelineState) -> Dict[str, Any]:
    """
    Module 9: Final Answer Generation
    Generates the final answer from retrieved chunks.
    """
    start_time = time.time()
    query = state.get("query", "")
    module_7_retrieval_output = state.get("module_7_retrieval_output", [])
    temporal_vectors = state.get("temporal_vectors", {})
    model_name = state.get("model_name", DEFAULT_MODEL_NAME)
    pipeline_start_time = state.get("pipeline_start_time", start_time)
    
    if not query:
        raise ValueError("Query is required for Module 9")
    
    logger.info("[Module 9] Starting - Generating final answer...")
    
    response = generate_from_retrieval_output(
        query=query,
        module_7_retrieval_output=module_7_retrieval_output,
        temporal_vectors=temporal_vectors,
        model_name=model_name
    )
    
    execution_time = time.time() - start_time
    logger.info(f"[Module 9] Completed in {execution_time:.2f} seconds")
    
    # Calculate response time: from Module 6 start to Module 9 completion
    response_time = time.time() - pipeline_start_time
    
    return {
        "module_9_output": response.get("response"),
        "temporal_analysis": response.get("temporal_analysis"),
        "response_time": response_time
    }


def module_10_metrics_node(state: PipelineState) -> Dict[str, Any]:
    """
    Module 10: Metrics Calculation
    Calculates evaluation metrics for the pipeline output.
    """
    start_time = time.time()
    query = state.get("query", "")
    answer = state.get("module_9_output", "")
    module_7_retrieval_output = state.get("module_7_retrieval_output", [])
    model_name = state.get("model_name", DEFAULT_MODEL_NAME)
    device = state.get("device", DEFAULT_DEVICE)
    pipeline_start_time = state.get("pipeline_start_time", start_time)
    module_6_output = state.get("module_6_output", {}) or {}

    if not query or not answer:
        logger.warning("[Module 10] Missing query or answer, skipping metrics calculation")
        return {"module_10_metrics_output": {}}

    logger.info("[Module 10] Starting - Calculating evaluation metrics...")

    # Extract evidence texts from retrieval output
    evidence_texts = []
    if module_7_retrieval_output:
        evidence_texts = [chunk.get("text", "") for chunk in module_7_retrieval_output if chunk.get("text")]
        logger.debug(f"[Module 10] Extracted evidence texts count: {len(evidence_texts)}")

    # Prepare evidence for metrics (can be list or single string)
    evidence = evidence_texts if evidence_texts else ""

    metrics = {}

    try:
        # 1. Causal Alignment Score (LLM-as-a-Judge)
        logger.info("[Module 10] Calculating Causal Alignment Score...")
        metrics["causal_alignment_score"] = causal_alignment_score(
            query=query,
            answer=answer,
            evidence=evidence if evidence else None,
            model=model_name
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Causal Alignment Score: {e}")
        metrics["causal_alignment_score"] = None

    try:
        # 2. Faithfulness Score (LLM-as-a-Judge)
        logger.info("[Module 10] Calculating Faithfulness Score...")
        if evidence:
            metrics["faithfulness_score"] = faithfulness_score(
                answer=answer,
                evidence=evidence,
                model=model_name
            )
        else:
            metrics["faithfulness_score"] = None
            logger.warning("[Module 10] No evidence available for Faithfulness Score")
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Faithfulness Score: {e}")
        metrics["faithfulness_score"] = None

    try:
        # 3. Evidence Match Score (Answer ↔ Evidence Similarity) (Embeddings)
        logger.info("[Module 10] Calculating Evidence Match Score...")
        if evidence:
            metrics["evidence_match_score"] = evidence_match_score(
                answer=answer,
                evidence=evidence,
                embed_model=DEFAULT_EMBED_MODEL,
                device=device
            )
        else:
            metrics["evidence_match_score"] = None
            logger.warning("[Module 10] No evidence available for Evidence Match Score")
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Evidence Match Score: {e}")
        metrics["evidence_match_score"] = None

    try:
        # 4. Semantic Relevance Score (Query ↔ Answer Similarity) (Embeddings)
        logger.info("[Module 10] Calculating Semantic Relevance Score...")
        metrics["semantic_relevance_score"] = semantic_relevance_score(
            query=query,
            answer=answer,
            embed_model=DEFAULT_EMBED_MODEL,
            device=device
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Semantic Relevance Score: {e}")
        metrics["semantic_relevance_score"] = None

    try:
        # 5. Response Time (Calculated from Module 6 to Module 9)
        response_time = state.get("response_time")
        if response_time is not None:
            metrics["response_time"] = response_time
            logger.info(f"[Module 10] Response Time: {response_time:.2f} seconds")
        else:
            metrics["response_time"] = None
            logger.warning("[Module 10] Response time not available")
    except Exception as e:
        logger.error(f"[Module 10] Error getting Response Time: {e}")
        metrics["response_time"] = None

    try:
        # 6. Groundedness Score (Answer Sentences ↔ Evidence Similarity) (Embeddings)
        logger.info("[Module 10] Calculating Groundedness Score...")
        if evidence:
            metrics["groundedness_score"] = groundedness_score(
                answer=answer,
                evidence=evidence,
                embed_model=DEFAULT_EMBED_MODEL,
                device=device
            )
        else:
            metrics["groundedness_score"] = None
            logger.warning("[Module 10] No evidence available for Groundedness Score")
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Groundedness Score: {e}")
        metrics["groundedness_score"] = None

    # ------------------ Additional metrics ------------------

    try:
        # 7. Response Accuracy (binary 0/1 via LLM judge)
        logger.info("[Module 10] Calculating Response Accuracy...")
        metrics["response_accuracy"] = response_accuracy(
            query=query,
            answer=answer,
            model=model_name
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Response Accuracy: {e}")
        metrics["response_accuracy"] = None

    try:
        # 8. Response Completeness (binary 0/1 via LLM judge)
        logger.info("[Module 10] Calculating Response Completeness...")
        metrics["response_completeness"] = response_completeness(
            query=query,
            answer=answer,
            model=model_name
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Response Completeness: {e}")
        metrics["response_completeness"] = None

    try:
        # 9. Error Rate (binary 0/1 via LLM judge)
        logger.info("[Module 10] Calculating Error Rate...")
        metrics["error_rate"] = error_rate(
            query=query,
            answer=answer,
            model=model_name
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Error Rate: {e}")
        metrics["error_rate"] = None

    try:
        # 10 & 11. Multi-Hop Handling and Out-of-Scope Handling
        # try to infer difficulty from Module 6 output or state; default to "simple"
        query_difficulty = str(
            module_6_output.get("difficulty")
            or module_6_output.get("query_difficulty")
            or state.get("query_difficulty")
            or "simple"
        )

        logger.info("[Module 10] Calculating Multi-Hop Handling Accuracy...")
        metrics["multi_hop_handling_accuracy"] = multi_hop_handling_accuracy(
            query=query,
            answer=answer,
            query_difficulty=query_difficulty,
            model=model_name
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Multi-Hop Handling Accuracy: {e}")
        metrics["multi_hop_handling_accuracy"] = None

    try:
        logger.info("[Module 10] Calculating Out-of-Scope Handling Accuracy...")
        metrics["out_of_scope_handling_accuracy"] = out_of_scope_handling_accuracy(
            query=query,
            answer=answer,
            query_difficulty=query_difficulty,
            model=model_name
        )
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Out-of-Scope Handling Accuracy: {e}")
        metrics["out_of_scope_handling_accuracy"] = None

    try:
        # 12. Follow-Up Connection Score (requires follow-up inputs)
        follow_query = state.get("follow_up_query") or module_6_output.get("followup_query")
        follow_answer = state.get("follow_up_answer") or state.get("module_9_output_followup")
        relation = state.get("relation") or module_6_output.get("relation")

        if follow_query and follow_answer and relation:
            logger.info("[Module 10] Calculating Follow-Up Connection Score...")
            metrics["follow_up_connection_score"] = follow_up_connection_score(
                query=query,
                answer=answer,
                follow_query=follow_query,
                follow_answer=follow_answer,
                relation=relation,
                model=model_name
            )
        else:
            metrics["follow_up_connection_score"] = None
            logger.info("[Module 10] No follow-up data found; skipping Follow-Up Connection Score")
    except Exception as e:
        logger.error(f"[Module 10] Error calculating Follow-Up Connection Score: {e}")
        metrics["follow_up_connection_score"] = None

    # --------------------------------------------------------

    execution_time = time.time() - start_time
    logger.info(f"[Module 10] Completed in {execution_time:.2f} seconds")

    return {"module_10_metrics_output": metrics}


# ---------- Build Graph ----------
def create_pipeline_graph() -> StateGraph:
    """Create and configure the LangGraph pipeline"""
    graph = StateGraph(PipelineState)
    
    # Add nodes
    graph.add_node("module_6", module_6_node)
    graph.add_node("module_7_filter", module_7_filter_node)
    graph.add_node("module_7_retrieval", module_7_retrieval_node)
    graph.add_node("module_8", module_8_node)
    graph.add_node("module_9", module_9_node)
    graph.add_node("module_10_metrics", module_10_metrics_node)
    
    # Set entry point
    graph.set_entry_point("module_6")
    
    # Add edges (sequential pipeline)
    graph.add_edge("module_6", "module_7_filter")
    graph.add_edge("module_7_filter", "module_7_retrieval")
    graph.add_edge("module_7_retrieval", "module_8")
    graph.add_edge("module_8", "module_9")
    graph.add_edge("module_9", "module_10_metrics")
    
    # Set finish point
    graph.set_finish_point("module_10_metrics")
    
    return graph


# ---------- Main Execution ----------
def run_pipeline_dataset(
    query: str,
    state_memory_json: str = "",
    csv_file: str = DEFAULT_CSV_FILE,
    model_name: str = DEFAULT_MODEL_NAME,
    faiss_path: str = DEFAULT_FAISS_PATH,
    faiss_index: str = DEFAULT_FAISS_INDEX_FILE,
    device: str = DEFAULT_DEVICE,
    output_file: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run the complete pipeline from Module 6 to Module 10.
    
    Args:
        query: User query string
        state_memory_json: Optional JSON string of past queries/plans
        csv_file: Path to CSV file with span_flow_metadata
        model_name: OpenAI model name (e.g., "gpt-5", "gpt-4")
        device: Device for sentence transformers ("cuda" or "cpu")
        output_file: Optional path to save final results as JSON
    
    Returns:
        Final pipeline state dictionary
    """
    # Create graph
    graph = create_pipeline_graph()
    compiled = graph.compile()
    
    # Initial state
    pipeline_start_time = time.time()
    initial_state: PipelineState = {
        "query": query,
        "state_memory_json": state_memory_json,
        "csv_file": csv_file,
        "faiss_path": faiss_path,
        "faiss_index": faiss_index,
        "model_name": model_name,
        "device": device,
        "pipeline_start_time": pipeline_start_time,
    }
    
    # Run pipeline
    logger.info("=" * 80)
    logger.info("Starting Pipeline: Modules 6 → 7 (Filter) → 7 (Retrieval) → 8 → 9 → 10 (Metrics)")
    logger.info("=" * 80)
    
    final_state = compiled.invoke(initial_state)
    
    pipeline_total_time = time.time() - pipeline_start_time
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("Pipeline Execution Complete")
    logger.info("=" * 80)
    logger.info(f"\nQuery: {final_state.get('query', 'N/A')}")
    logger.info(f"\nModule 6 (Planner): ✓")
    logger.info(f"Module 7 Filter: ✓")
    logger.info(f"Module 7 Retrieval: ✓ ({len(final_state.get('module_7_retrieval_output', []))} chunks)")
    logger.info(f"Module 8 (Analytics): ✓")
    logger.info(f"Module 9 (Generation): ✓")
    logger.info(f"Module 10 (Metrics): ✓")
    
    # Display metrics if available
    metrics = final_state.get("module_10_metrics_output", {})
    if metrics:
        print(metrics)
        logger.info(f"\nMetrics:")
        for metric_name, metric_value in metrics.items():
            if metric_value is not None:
                logger.info(f"  - {metric_name}: {metric_value}")
        
    
    logger.info(f"\nTotal Pipeline Execution Time: {pipeline_total_time:.2f} seconds")
    
    # Save to file if requested
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_state, f, indent=2, default=str)
        print(f"\nResults saved to: {output_file}")
    
    return final_state

# TESTING THE PIPELINE

if __name__ == "__main__":
    example_query = "Why are my gold customers complaining about late deliveries and what are the reasons for delivery to a wrong address broken out by percentage?"
    
    final_state = run_pipeline_dataset(
        query=example_query,
        state_memory_json="",
        csv_file="data/short_updated.csv",
        chromadb_collection="support_dialogs",
        chromadb_path="/kaggle/working/chromadb",
        model_name="gpt-5",
        device=DEFAULT_DEVICE,  # Uses CUDA if available, otherwise CPU
        output_file="pipeline_output.json"
    )
    
    # Print final answer
    print("\n" + "=" * 80)
    print("Final Answer:")
    print("=" * 80)
    print(final_state.get("module_9_output", "No answer generated"))

