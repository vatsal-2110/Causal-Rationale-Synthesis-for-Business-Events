import numpy as np
from constants import ALL_BUSINESS_LABELS, ALL_CONV_MARKERS, k

def one_hot(labels, ref_list):
    """Creates a one-hot encoded vector weighted by presence."""
    vec = np.zeros(len(ref_list))

    if not labels:
        return vec
    if isinstance(labels, str):
        labels = [labels]
    for l in labels:
        if l in ref_list:
            vec[ref_list.index(l)] = 1
    return vec

def get_top_k(vec, ref_list, turns):
    """Extracts top k labels based on vector scores and presence in turns."""
    idx = np.argsort(vec)[::-1]
    result = []

    for i in idx[:k]:
        if vec[i] > 0:
            for t in turns:
                if ref_list[i] in t.get('turn_business_label', []) or \
                   ref_list[i] in t.get('turn_conv_marker', []):
                    result.append(ref_list[i])
                    break
    result = list(dict.fromkeys(result))
    return result

def compute_vectors_and_labels(turns):
    """
    Aggregates vectors for a list of turns and calculates top labels.
    Returns: (combined_vector_list, business_labels, conv_markers)
    """
    b_vecs, c_vecs = [], []

    for t in turns:
        causal = t.get("causal_score", 0)

        # Calculate weighted vectors
        b = one_hot(t.get("turn_business_label", []), ALL_BUSINESS_LABELS) * causal
        c = one_hot(t.get("turn_conv_marker", []), ALL_CONV_MARKERS) * causal

        b_vecs.append(b)
        c_vecs.append(c)

    # Max pool the vectors
    final_b = np.max(b_vecs, axis=0) if b_vecs else np.zeros(len(ALL_BUSINESS_LABELS))
    final_c = np.max(c_vecs, axis=0) if c_vecs else np.zeros(len(ALL_CONV_MARKERS))

    # Get Top K Labels
    top_business = get_top_k(final_b, ALL_BUSINESS_LABELS, turns)
    top_conv = get_top_k(final_c, ALL_CONV_MARKERS, turns)

    combined_vector = final_b.tolist() + final_c.tolist()

    return combined_vector, top_business, top_conv