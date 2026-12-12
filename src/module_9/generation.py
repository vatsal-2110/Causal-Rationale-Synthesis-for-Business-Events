from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import sys
import numpy as np


current_dir = os.path.dirname(__file__)
prompts_path = os.path.join(current_dir, "..", "prompts")
sys.path.append(os.path.abspath(prompts_path))

from module_9_prompt import GENERATION_PROMPT, USER_PROMPT as USER_PROMPT_TEMPLATE
import argparse
load_dotenv()

def auto_thresholds(temporal_vectors,
                pct_slope=5,       # negative slope cutoff = bottom 5% slopes
                pct_vol=90,        # volatility cutoff = 90th percentile of std
                dip_pct=90,        # mid-dip cutoff = 90th percentile of (early-mid)
                recovery_pct=75):  # recovery cutoff = 75th percentile of (late-mid)
    slopes, vols, diffs_mid_early, diffs_late_mid = [], [], [], []
    for v in temporal_vectors:
        v = np.array(v, dtype=float)
        L = len(v)
        if L == 0:
            continue
        t = np.arange(L)
        slopes.append(np.polyfit(t, v, 1)[0] if L >= 2 else 0.0)
        vols.append(v.std())
        one = L // 3
        two = 2 * L // 3
        early = v[:one].mean() if one>0 else v.mean()
        mid   = v[one:two].mean() if two-one>0 else v.mean()
        late  = v[two:].mean() if L-two>0 else v.mean()
        diffs_mid_early.append(early - mid)
        diffs_late_mid.append(late - mid)

    # safety if lists empty
    def pct(arr, p, fallback):
        return float(np.percentile(arr, p)) if arr else fallback

    return {
        "slope_threshold": pct(slopes, pct_slope, -0.005),
        "volatility_threshold": pct(vols, pct_vol, 0.3),
        "dip_threshold": pct(diffs_mid_early, dip_pct, 0.05),
        "recovery_threshold": pct(diffs_late_mid, recovery_pct, 0.05)
    }


def analyze_trends(temporal_vectors,
                ids=None,
                slope_threshold=-0.005,
                dip_threshold=0.05,
                recovery_threshold=0.05,
                volatility_threshold=0.3,
                return_examples=5):
    """
    Returns counts, percentages, and example ids for four categories.
    Defaults tuned for sentiment in [-1, 1].
    You can call auto_thresholds(...) to compute data-driven thresholds.
    """

    if ids is None:
        ids = list(range(len(temporal_vectors)))
    n = len(temporal_vectors)

    counts = {"increasing_neg": 0, "mid_dip": 0, "recovery": 0, "volatile": 0}
    examples = {"increasing_neg": [], "mid_dip": [], "recovery": [], "volatile": []}
    mins, maxs, lengths = [], [], []
    skipped_empty = 0

    for idx, v in enumerate(temporal_vectors):
        vid = ids[idx]
        v = np.array(v, dtype=float)
        L = len(v)
        lengths.append(L)
        if L == 0:
            skipped_empty += 1
            continue

        mins.append(v.min())
        maxs.append(v.max())

        t = np.arange(L)
        slope = np.polyfit(t, v, 1)[0] if L >= 2 else 0.0

        one = L // 3
        two = 2 * L // 3
        early = v[:one].mean() if one > 0 else v.mean()
        mid   = v[one:two].mean() if two-one > 0 else v.mean()
        late  = v[two:].mean() if L-two > 0 else v.mean()
        vol = v.std()

        if slope < slope_threshold:
            counts["increasing_neg"] += 1
            if len(examples["increasing_neg"]) < return_examples:
                examples["increasing_neg"].append((vid, float(slope), L))

        if (early - mid) > dip_threshold:
            counts["mid_dip"] += 1
            if len(examples["mid_dip"]) < return_examples:
                examples["mid_dip"].append((vid, float(early - mid), L))

        if (late - mid) > recovery_threshold:
            counts["recovery"] += 1
            if len(examples["recovery"]) < return_examples:
                examples["recovery"].append((vid, float(late - mid), L))

        if vol > volatility_threshold:
            counts["volatile"] += 1
            if len(examples["volatile"]) < return_examples:
                examples["volatile"].append((vid, float(vol), L))

    pct = lambda c: (counts[c] / n) * 100 if n else 0.0

    results = {
        "n_transcripts_total": n,
        "n_empty_skipped": skipped_empty,
        "counts": counts,
        "percentages": {
            "increasing_negativity_pct": pct("increasing_neg"),
            "mid_conversation_dip_pct": pct("mid_dip"),
            "positive_recovery_pct": pct("recovery"),
            "highly_volatile_pct": pct("volatile")
        },
        "examples": examples,
        "value_range": {"min": float(np.min(mins)) if mins else None,
                        "max": float(np.max(maxs)) if maxs else None},
        "length_stats": {
            "min_len": int(np.min(lengths)) if lengths else 0,
            "max_len": int(np.max(lengths)) if lengths else 0,
            "median_len": float(np.median(lengths)) if lengths else 0
        },
        "used_thresholds": {
            "slope_threshold": slope_threshold,
            "dip_threshold": dip_threshold,
            "recovery_threshold": recovery_threshold,
            "volatility_threshold": volatility_threshold
        }
    }
    return results


def generate_temporal_analysis(
    trend_results: dict,
    user_query: str = "",
    model_name: str = "gpt-5",
    client_instance: OpenAI = None,
    temperature: float = 0.2
) -> str:
    """
    Generate a temporal-analysis answer using TEMPORAL_ANALYSIS_PROMPT.

    Args:
        trend_results: the dict returned by analyze_trends (must contain `percentages` keys)
        user_query: additional user query to include in the prompt
        model_name: model to call
        client_instance: optional OpenAI client (uses global `client` if None)
        temperature: sampling temperature for generation

    Returns:
        Generated string (assistant content)
    """
    from module_9_prompt import TEMPORAL_ANALYSIS_PROMPT
    
    # choose client
    c = client_instance or globals().get("client")
    if c is None:
        API_KEY = os.getenv("OPENAI_API_KEY")
        c = OpenAI(api_key=API_KEY)

    # defensive access & rounding
    pct = trend_results.get("percentages", {})
    inc = round(pct.get("increasing_negativity_pct", 0.0), 2)
    dip = round(pct.get("mid_conversation_dip_pct", 0.0), 2)
    rec = round(pct.get("positive_recovery_pct", 0.0), 2)
    vol = round(pct.get("highly_volatile_pct", 0.0), 2)

    # format the prompt using values computed above
    prompt_text = TEMPORAL_ANALYSIS_PROMPT.format(
        increasing_negativity_pct=inc,
        mid_conversation_dip_pct=dip,
        positive_recovery_pct=rec,
        highly_volatile_pct=vol,
        user_query=user_query or ""
    )

    # send to model (use prompt_text as system content)
    resp = c.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": prompt_text}
        ],
    )

    # return assistant text (same pattern as your existing generate())
    return resp.choices[0].message.content


def run_temporal_analysis(temporal_vectors: dict, model_name: str = "gpt-5") -> dict:
    """
    Run temporal analysis on filter output from results.json.
    
    Args:
        temporal_vectors: Dict containing temporal vectors of each hop_id
        model_name: OpenAI model to use for generation
    
    Returns:
        Dictionary mapping hop keys to generated temporal analysis text
    """
    temporal_results = {}
    
    temporal_results = {}

    for key, temporal_list in temporal_vectors.items():
        temporal_list = [t for t in temporal_list if len(t) > 0]

        if len(temporal_list) > 0:
            print(f"[TEMPORAL] Processing hop {key} with {len(temporal_list)} temporal vectors...")

            auto = auto_thresholds(temporal_list)

            res = analyze_trends(
                temporal_list,
                ids=None,
                slope_threshold=auto["slope_threshold"],
                dip_threshold=auto["dip_threshold"],
                recovery_threshold=auto["recovery_threshold"],
                volatility_threshold=auto["volatility_threshold"],
                return_examples=10
            )

            user_query = "Analyze these temporal sentiment patterns and provide insights on conversation dynamics."

            analysis = generate_temporal_analysis(
                trend_results=res,
                user_query=user_query,
                model_name=model_name
            )

            temporal_results[key] = analysis

            print(f"[TEMPORAL] Hop {key}:\n{analysis}\n")

        else:
            print(f"[TEMPORAL] Hop {key}: No temporal vectors found, skipping")

    return temporal_results


API_KEY = os.getenv("OPENAI_API_KEY")
SYSTEM_PROMPT= GENERATION_PROMPT

client = OpenAI(api_key=API_KEY)

def generate_from_retrieval_output(
    query: str,
    module_7_retrieval_output: list,
    temporal_vectors: dict,
    model_name: str = "gpt-5"
) -> dict:
    chunks_text = ""
    if module_7_retrieval_output:
        chunk_texts = [item.get("text", "") for item in module_7_retrieval_output]
        chunks_text = "\n\n".join([f"Chunk {i+1}: {text}" for i, text in enumerate(chunk_texts)])
    else:
        chunks_text = "No chunks retrieved."

    if temporal_vectors:
        print("===========================================================")
        print(f"Printing temporal analysis {temporal_results}")
        print("===========================================================")
        temporal_results = run_temporal_analysis(temporal_vectors=temporal_vectors, model_name=model_name)
    else:
        temporal_results = ""

    
    # Generate final answer
    final_answer = generate(
        query=query,
        retrieved_chunks=chunks_text,
        model_name=model_name
    )

    print("===========================================================")
    print(f"Printing answer {final_answer}")
    print("===========================================================")
    return {"response": final_answer, "temporal_analysis": temporal_results}


def generate(query: str, retrieved_chunks: str, model_name: str = "gpt-5") -> dict:
    
    USER_PROMPT = USER_PROMPT_TEMPLATE.format(
        USER_QUERY=query,
        CHUNKS_TEXT=retrieved_chunks
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT}
        ],
    )
    content = response.choices[0].message.content
    return content

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query")
    p.add_argument("--retrieval-file")
    p.add_argument("--temporal-file")
    p.add_argument("--model", default="gpt-5")
    args = p.parse_args()

    with open(args.retrieval_file) as f: module_7_retrieval_output = json.load(f)
    with open(args.temporal_file) as f: temporal_vectors = json.load(f)

    resp = generate_from_retrieval_output(
        query=args.query,
        module_7_retrieval_output=module_7_retrieval_output,
        temporal_vectors=temporal_vectors,
        model_name=args.model
    )

    print(json.dumps(resp, indent=2))

if __name__ == "__main__":
    main()