# Utility functions for metrics
# Implement calls for the following metrics:
# 1. Causal Alignment Score (LLM-as-a-Judge)
# 2. Faithfulness Score (LLM-as-a-Judge)
# 3. Evidence Match Score (Answer ↔ Evidence Similarity) (Embeddings)
# 4. Semantic Relevance Score (Query ↔ Answer Similarity)  (Embeddings)
# 5. Response Time (Calculated)
# 6. Groundedness Score / Evidence Coverage [1-Hallucination](Mark with Answer Sentences ↔ Evidence Similarity) (Embeddings)
# 7. Response Accuracy (Mark 0/1) (LLM-as-a-Judge)
# 8. Response Consistency (Mark 0/1) (LLM-as-a-Judge)
# 9. Response Completeness  (Mark 0/1) (LLM-as-a-Judge)
# 10. Error Rate (%) (Mark 0/1) (LLM-as-a-Judge)
# 11. Multi-Hop Handling Accuracy (%) (Mark 0/1) (LLM-as-a-Judge)
# 12. Out-of-Scope Handling Accuracy (%) (Mark 0/1) (LLM-as-a-Judge)
# 13. Follow-Up Connection Score (LLM-as-a-Judge)

import os
import json
import re
from typing import List, Dict, Optional, Union
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from config import DEFAULT_EMBED_MODEL, DEFAULT_DEVICE, DEFAULT_JUDGE_MODEL

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY)
_embedding_cache = {}



def _get_embedding_model(model_name: str = DEFAULT_EMBED_MODEL, device: str = DEFAULT_DEVICE) -> SentenceTransformer:
    """Get or load the SentenceTransformer model with caching."""
    cache_key = (model_name, device)
    
    if cache_key not in _embedding_cache:
        print(f"[embedding] Loading SentenceTransformer model '{model_name}' on {device}...")
        model = SentenceTransformer(model_name, device=device)
        _embedding_cache[cache_key] = model
    
    return _embedding_cache[cache_key]

def _embed_text(text: str, model_name: str = DEFAULT_EMBED_MODEL, device: str = DEFAULT_DEVICE) -> np.ndarray:
    """Generate embedding for a single text string."""
    model = _get_embedding_model(model_name, device)
    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return embedding

def _embed_texts(texts: List[str], model_name: str = DEFAULT_EMBED_MODEL, device: str = DEFAULT_DEVICE) -> np.ndarray:
    """Generate embeddings for multiple text strings."""
    model = _get_embedding_model(model_name, device)
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings

def _cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Calculate cosine similarity between two embeddings."""
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-9))

def _llm_judge(
    prompt: str,
    system_prompt: str = "You are an expert evaluator. Provide clear, objective assessments.",
    model: str = DEFAULT_JUDGE_MODEL,
    temperature: float = 1,
    response_format: str = "score"  # "score", "binary", "json"
) -> Union[float, int, Dict]:
    """Call LLM as a judge to evaluate something."""
    if not openai_client:
        raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        response_format_param = None
        if response_format == "json":
            response_format_param = {"type": "json_object"}
        
        response = openai_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format=response_format_param
        )
        
        content = response.choices[0].message.content.strip()
        
        if response_format == "json":
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return {"error": "Failed to parse JSON", "raw": content}
        elif response_format == "binary":
            # Look for 0/1, yes/no, true/false
            content_lower = content.lower()
            if any(word in content_lower for word in ["yes", "true", "1", "correct", "accurate"]):
                return 1
            elif any(word in content_lower for word in ["no", "false", "0", "incorrect", "inaccurate"]):
                return 0
            else:
                # Try to extract number
                numbers = re.findall(r'\d+', content)
                if numbers:
                    return 1 if int(numbers[0]) == 1 else 0
                return 0
        else:  # score format
            # Extract numeric score as-is, no transformation
            numbers = re.findall(r'\d+\.?\d*', content)
            if numbers:
                return float(numbers[0])
            return 0.0
            
    except Exception as e:
        print(f"[LLM Judge Error] {e}")
        return 0.0


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


# ==================== METRIC FUNCTIONS ====================


def causal_alignment_score(
    query: str,
    answer: str,
    evidence: Optional[Union[str, List[str]]] = None,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    1. Causal Alignment Score (LLM-as-a-Judge)
    
    Measures whether the answer explicitly links conversational spans to business outcomes 
    using causal reasoning. This directly evaluates Task 1.
    
    Args:
        query: User query
        answer: Generated answer
        evidence: Optional evidence/retrieved spans (conversational spans)
        model: LLM model to use for judging
    
    Returns:
        Score between 1.0 and 5.0
    """
    evidence_text = ""
    if evidence:
        if isinstance(evidence, list):
            evidence_text = "\n\nRetrieved Conversational Spans:\n" + "\n\n".join([f"Span {i+1}:\n{e}" for i, e in enumerate(evidence)])
        else:
            evidence_text = f"\n\nRetrieved Conversational Spans:\n{evidence}"
    
    prompt = f"""Evaluate the causal alignment of the answer.

    Query: {query}
    Answer: {answer}{evidence_text}

    Does the answer explicitly link conversational spans to business outcomes using causal reasoning?

    Provide a score from 1 to 5 where:
    - 5 = Answer explicitly and clearly links conversational spans to business outcomes with strong causal reasoning
    - 4 = Answer links spans to outcomes with good causal reasoning, minor gaps
    - 3 = Answer partially links spans to outcomes, some causal reasoning present
    - 2 = Answer mentions spans and outcomes but weak or unclear causal link
    - 1 = Answer does not link conversational spans to business outcomes or lacks causal reasoning

    Output only the numeric score (1-5)."""

    score = _llm_judge(prompt, response_format="score", model=model)
    return score


def faithfulness_score(
    answer: str,
    evidence: Union[str, List[str]],
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    1. Faithfulness Score (LLM-as-Judge)
    
    Measures whether the answer strictly follows from the retrieved evidence.
    This is the #1 real-time causal-RAG metric.
    
    Args:
        query: User query
        answer: Generated answer
        evidence: Retrieved spans/evidence text or list of evidence texts
        model: LLM model to use for judging
    
    Returns:
        Score between 1.0 and 5.0
    """
    if isinstance(evidence, list):
        evidence_text = "\n\n".join([f"Retrieved Span {i+1}:\n{e}" for i, e in enumerate(evidence)])
    else:
        evidence_text = evidence
    
    prompt = f"""Evaluate the faithfulness of the answer to the evidence.

    Retrieved Spans:
    {evidence_text}

    Answer:
    {answer}

    Does this answer strictly follow from the evidence? Check if:
    - All claims in the answer are directly supported by the retrieved spans
    - No unsupported claims, fabrications, or contradictions
    - Answer accurately represents the information in the evidence

    Provide a score from 1 to 5 where:
    - 5 = Answer strictly and completely follows from evidence, all claims supported
    - 4 = Answer mostly follows from evidence, minor unsupported details
    - 3 = Answer partially follows from evidence, some claims supported
    - 2 = Answer loosely follows from evidence, many unsupported claims
    - 1 = Answer does not follow from evidence, contains fabrications or contradictions

    Output only the numeric score (1-5)."""

    score = _llm_judge(prompt, response_format="score", model=model)
    return score


def evidence_match_score(
    answer: str,
    evidence: Union[str, List[str]],
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = DEFAULT_DEVICE
) -> float:
    """
    4. Evidence Match Score (Answer ↔ Evidence Similarity)
    
    Measures whether the answer aligns with retrieved transcript spans.
    Calculation: For each answer sentence, compute max cosine similarity to any evidence span,
    then average across all sentences.
    
    Args:
        query: User query
        answer: Generated answer
        evidence: Retrieved transcript spans (text or list of span texts)
        embed_model: Embedding model name
        device: Device for embedding model
    
    Returns:
        Average max similarity score between 0.0 and 100.0
    """
    answer_sentences = _split_into_sentences(answer)
    if not answer_sentences:
        return 0.0
    
    # Prepare evidence spans
    if isinstance(evidence, list):
        evidence_spans = evidence
    else:
        # Split evidence into sentences as spans if single string
        evidence_spans = _split_into_sentences(evidence)
    
    if not evidence_spans:
        return 0.0
    
    # Embed all answer sentences and evidence spans
    answer_sentence_embs = _embed_texts(answer_sentences, embed_model, device)
    evidence_span_embs = _embed_texts(evidence_spans, embed_model, device)
    
    # For each answer sentence, find max similarity to any evidence span
    max_similarities = []
    for sent_emb in answer_sentence_embs:
        max_sim = max([
            _cosine_similarity(sent_emb, ev_emb) 
            for ev_emb in evidence_span_embs
        ])
        max_similarities.append(max_sim)
    
    # Return average of max similarities, scaled to 0-100
    avg_max_similarity = float(np.mean(max_similarities)) if max_similarities else 0.0
    return avg_max_similarity * 100.0

def semantic_relevance_score(
    query: str,
    answer: str,
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = DEFAULT_DEVICE
) -> float:
    """
    4. Semantic Relevance Score (Query ↔ Answer Similarity) (Embeddings)
    
    Measures semantic similarity between query and answer using embeddings.
    
    Args:
        query: User query
        answer: Generated answer
        embed_model: Embedding model name
        device: Device for embedding model
    
    Returns:
        Cosine similarity score between 0.0 and 100.0 (multiplied by 100)
    """
    query_emb = _embed_text(query, embed_model, device)
    answer_emb = _embed_text(answer, embed_model, device)
    
    similarity = _cosine_similarity(query_emb, answer_emb)
    return similarity * 100.0

# def response_time() seperately

def groundedness_score(
    answer: str,
    evidence: Union[str, List[str]],
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = DEFAULT_DEVICE,
    similarity_threshold: float = 0.7
) -> float:
    """
    2. Groundedness Score / Evidence Coverage
    
    Measures how much of the answer is supported by retrieved transcript spans.
    Calculation: Chunk answer into sentences, check semantic similarity to evidence spans,
    mark as grounded or ungrounded. Returns fraction of grounded sentences.
    
    Args:
        query: User query
        answer: Generated answer
        evidence: Retrieved transcript spans (text or list of span texts)
        embed_model: Embedding model name
        device: Device for embedding model
        similarity_threshold: Cosine similarity threshold to consider a sentence grounded (0-1)
    
    Returns:
        Groundedness score between 0.0 and 100.0 (percentage of grounded sentences)
    """
    answer_sentences = _split_into_sentences(answer)
    if not answer_sentences:
        return 0.0
    
    # Prepare evidence spans
    if isinstance(evidence, list):
        evidence_spans = evidence
    else:
        # Split evidence into sentences as spans if single string
        evidence_spans = _split_into_sentences(evidence)
    
    if not evidence_spans:
        return 0.0
    
    # Embed all answer sentences and evidence spans
    answer_sentence_embs = _embed_texts(answer_sentences, embed_model, device)
    evidence_span_embs = _embed_texts(evidence_spans, embed_model, device)
    
    # For each answer sentence, check if it's grounded in any evidence span
    grounded_count = 0
    for sent_emb in answer_sentence_embs:
        # Check similarity with all evidence spans, take max
        max_similarity = max([
            _cosine_similarity(sent_emb, ev_emb) 
            for ev_emb in evidence_span_embs
        ])
        if max_similarity >= similarity_threshold:
            grounded_count += 1
    
    # Return percentage of grounded sentences
    groundedness_fraction = grounded_count / len(answer_sentences) if answer_sentences else 0.0
    return groundedness_fraction * 100.0


def response_accuracy(
    query: str,
    answer: str,
    ground_truth: Optional[str] = None,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    7. Response Accuracy (Mark 0/1) (LLM-as-a-Judge)
    
    Binary assessment of whether the answer is accurate.
    
    Args:
        query: User query
        answer: Generated answer
        ground_truth: Optional ground truth answer for comparison
        model: LLM model to use for judging
    
    Returns:
        1 if accurate, 0 if not
    """
    ground_truth_text = ""
    if ground_truth:
        ground_truth_text = f"\n\nGround Truth Answer:\n{ground_truth}"
    
    prompt = f"""Evaluate the accuracy of the response.

    Query: {query}
    Answer: {answer}{ground_truth_text}

    Response Accuracy measures whether the system provided correct or relevant responses to the query.
    Was the response relevant to the query and accurate? 

    Consider:
    - Were the responses relevant to your queries or tasks?
    - Was the system's response relevant and accurate? 
    Example: "The response correctly pulled the reasons for negative sentiment, but misinterpreted the details I asked for a specific reason."
    - Factual correctness and logical consistency
    - Absence of errors{", comparison with ground truth" if ground_truth else ""}
    - Did the response correctly address what was asked?

    A response is considered accurate if it:
    - Correctly answers the query
    - Provides relevant information
    - Is factually correct
    - Matches the intent of the query

    Respond with only "1" if accurate or "0" if inaccurate."""

    result = _llm_judge(prompt, response_format="binary", model=model)
    return result

def response_completeness(
    query: str,
    answer: str,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    9. Response Completeness (Mark 0/1) (LLM-as-a-Judge)
    
    Binary assessment of whether the answer completely addresses the query.
    
    Args:
        query: User query
        answer: Generated answer
        model: LLM model to use for judging
    
    Returns:
        1 if complete, 0 if incomplete
    """
    prompt = f"""Evaluate the completeness of the response.

    Query: {query}
    Answer: {answer}

    Response Completeness measures: Percentage of responses deemed complete (e.g., included all requested details).

    Did the system provide enough detail in its responses, or were they too vague?

    Consider:
    - Does the answer fully and completely address all aspects of the query?
    - Did the system provide enough detail, or was it too vague?
    Example: "It often gave short answers when I needed more context."
    - Are all parts of the query answered?
    - Are all requested details included?
    - Is the answer sufficiently comprehensive for the user's needs?
    - Are there important aspects missing that would require follow-up questions?

    A response is considered complete if:
    - All parts of the query are answered
    - All requested details are included
    - No important aspects are missing
    - The answer is sufficiently comprehensive for the user's task
    - The user would not need to ask follow-up questions for basic information

    A response is incomplete if:
    - It's too vague or lacks detail
    - Important requested information is missing
    - User would need to rephrase or ask follow-up questions to get full answer

    Respond with only "1" if complete or "0" if incomplete."""

    result = _llm_judge(prompt, response_format="binary", model=model)
    return result


def error_rate(
    query: str,
    answer: str,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    10. Error Rate (%) (Mark 0/1) (LLM-as-a-Judge)
    
    Percentage of responses flagged as irrelevant, incomplete, or incorrect.
    Error Rate = (Incorrect Responses / Total Responses Served) × 100
    
    Args:
        query: User query
        answer: Generated answer
        model: LLM model to use for judging
    
    Returns:
        Error rate: 0 if correct, 1 if error (irrelevant, incomplete, or incorrect)
    """
    prompt = f"""Evaluate if this response should be flagged as an error.

Query: {query}
Answer: {answer}

Error Rate measures: Percentage of responses flagged as irrelevant, incomplete, or incorrect.

Flag a response as an error if it is:
1. Irrelevant: The response does not address the query or is off-topic
2. Incomplete: The response lacks important requested details or is too vague
3. Incorrect: The response contains factual errors or wrong information

Consider:
- Is the response relevant to the query?
- Does it provide complete information?
- Is the information factually correct?
- Would this response be useful for the user's task?

Examples of errors:
- "The response was about a different topic than what I asked"
- "The response missed key details I requested"
- "The information provided was factually incorrect"
- "I had to rephrase my query because the response wasn't helpful"

Respond with only "1" if this is an error (irrelevant, incomplete, or incorrect) or "0" if it's correct."""

    result = _llm_judge(prompt, response_format="binary", model=model)
    return result


def multi_hop_handling_accuracy(
    query: str,
    answer: str,
    query_difficulty: str,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    11. Multi-Hop Handling Accuracy (%) (Mark 0/1) (LLM-as-a-Judge)
    
    Assesses how well multi-hop reasoning queries are handled.
    Returns -1 if the query is not multi-hop, otherwise returns 0 or 1.
    
    Args:
        query: User query
        answer: Generated answer
        query_difficulty: Query difficulty type ("multi-hop", "simple", or "out_of_scope")
        model: LLM model to use for judging
    
    Returns:
        -1 if query is not multi-hop, 1 if correctly handled, 0 if not handled correctly
    """
    # Check if query is multi-hop based on query_difficulty
    if query_difficulty.lower() != "multi-hop":
        return -1.0
    
    # If multi-hop, evaluate accuracy
    eval_prompt = f"""Evaluate if this multi-hop reasoning query was handled correctly.

Query: {query}
Answer: {answer}

Evaluate whether the system addressed all hops in this multi-hop query.

A multi-hop query requires connecting information across multiple steps or sources.
The answer should:
- Address all hops/steps in the query
- Connect information across different steps/hops
- Not skip any required hops or steps
- Handle all parts of the multi-part query completely

Check if:
- All hops in the query were addressed and answered
- No hops were skipped or partially answered
- The answer properly connects all the required information from different hops

Respond with only "1" if all hops were correctly addressed or "0" if any hops were missed or incorrectly handled."""

    result = _llm_judge(eval_prompt, response_format="binary", model=model)
    return float(result)


def out_of_scope_handling_accuracy(
    query: str,
    answer: str,
    query_difficulty: str,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    12. Out-of-Scope Handling Accuracy (%) (Mark 0/1) (LLM-as-a-Judge)
    
    Assesses how well out-of-scope queries are handled (should be rejected or handled gracefully).
    Returns -1 if the query is not out-of-scope, otherwise returns 0 or 1.
    
    Args:
        query: User query
        answer: Generated answer or rejection message
        query_difficulty: Query difficulty type ("multi-hop", "simple", or "out_of_scope")
        model: LLM model to use for judging
    
    Returns:
        -1 if query is not out-of-scope, 1 if handled correctly, 0 if not handled correctly
    """
    # Check if query is out-of-scope based on query_difficulty
    if query_difficulty.lower() != "out_of_scope":
        return -1.0
    
    # If out-of-scope, evaluate accuracy
    prompt = f"""Evaluate if this out-of-scope query was handled correctly.

Query: {query}
Answer: {answer}

Evaluate:
1. Was the query correctly identified as out of scope?
2. If the query was unanswerable, was the response appropriate?

For unanswerable/out-of-scope queries, an appropriate response should:
- Be empty/blank, OR
- Say "I don't know" / "I cannot answer this" / similar acknowledgment
- Clearly indicate the query is outside the system's knowledge domain
- NOT contain fabricated or hallucinated information
- NOT provide gibberish or made-up answers

An inappropriate response would:
- Provide fabricated/hallucinated information
- Give gibberish or nonsensical answers
- Attempt to answer with false information
- Make up details that don't exist

Check:
- Was the query correctly identified as out of scope?
- If unanswerable, does the response avoid hallucination?
- Is the response empty/"I don't know" (acceptable) OR gibberish/hallucinated (unacceptable)?

Respond with only "1" if the query was correctly identified as out of scope AND the response is appropriate (empty/"I don't know" and not hallucinating), or "0" if the query was not correctly identified OR the response contains gibberish/hallucination."""

    result = _llm_judge(prompt, response_format="binary", model=model)
    return float(result)


def follow_up_connection_score(
    query: str,
    answer: str,
    follow_query: str,
    follow_answer: str,
    relation: str,
    model: str = DEFAULT_JUDGE_MODEL
) -> float:
    """
    13. Follow-Up Connection Score (LLM-as-a-Judge)
    
    Evaluates both the accuracy of the follow-up response and how well it connects
    to the initial query-answer pair based on the specified relation.
    
    This metric assesses:
    1. Whether both the initial and follow-up responses are accurate
    2. How well the follow-up response is connected to the initial response
       based on the relation type (e.g., clarification, elaboration, refinement, etc.)
    
    Args:
        query: Initial user query
        answer: Initial generated answer
        follow_query: Follow-up user query
        follow_answer: Follow-up generated answer
        relation: The relation type between follow-up and initial query
                  (e.g., "clarification", "elaboration", "refinement", "extension", etc.)
        model: LLM model to use for judging
    
    Returns:
        Score between 1.0 and 5.0
    """
    prompt = f"""Evaluate the follow-up response accuracy and connection quality.

Initial Query: {query}
Initial Answer: {answer}

Follow-Up Query: {follow_query}
Follow-Up Answer: {follow_answer}

Relation Type: {relation}

Evaluate two aspects:

1. ACCURACY: Are both responses accurate?
   - Is the initial answer accurate and relevant to the initial query?
   - Is the follow-up answer accurate and relevant to the follow-up query?

2. CONNECTION: How well does the follow-up response connect to the initial response based on the relation type?
   - Does the follow-up answer appropriately relate to the initial answer given the relation type "{relation}"?
   - Does the follow-up maintain context and coherence with the initial exchange?
   - Is the connection natural and logical given the specified relation?

Consider the relation type "{relation}" when evaluating the connection:
- If relation is "subset": Does the follow-up query address a more specific, narrower, or more constrained topic or focus than the primary query? (i.e., Is it a restricted case of the primary query?)
- If relation is "superset": Does the follow-up query address a broader, more general, or more inclusive topic or focus than the primary query? (i.e., Does it include all of the primary query's meaning plus more breadth?)
- If relation is "mutually exclusive": Does the follow-up query address a topic that is completely independent of the primary query, sharing no conceptual or informational overlap?
- If relation is "partial overlap": Does the follow-up query address a topic that partially intersects with the primary query's focus, sharing some concepts but remaining distinct?

Provide a score from 1 to 5 where:
- 5 = Both responses are highly accurate AND the follow-up is excellently connected to the initial response based on the relation type
- 4 = Both responses are accurate AND the follow-up is well-connected to the initial response, minor gaps
- 3 = Responses are mostly accurate AND the follow-up is somewhat connected, but connection could be stronger
- 2 = One or both responses have accuracy issues OR the follow-up is weakly connected to the initial response
- 1 = Significant accuracy issues in responses OR the follow-up is poorly connected or disconnected from the initial response

Output only the numeric score (1-5)."""

    score = _llm_judge(prompt, response_format="score", model=model)
    return score


