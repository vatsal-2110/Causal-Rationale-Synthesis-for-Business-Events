import json
import csv
import os
from dotenv import load_dotenv

load_dotenv()

# parameters
threshold = 70
top_k = 5
classes = {
  "A": {
    "business_labels": ["BRQ"],
    "conversational_markers":[]
  },

  "B": {
    "business_labels": ["BRE"],
    "conversational_markers":[]
  },

  "C": {
    "business_labels": ["BRS"],
    "conversational_markers":[]
  },

  "D": {
    "business_labels": ["BIS"],
    "conversational_markers":[]
  },

  "E": {
    "business_labels": ["BIR"],
    "conversational_markers":[]
  },

  "F": {
    "business_labels": ["BRV"],
    "conversational_markers":[]
  },

  "G": {
    "conversational_markers": [],
    "business_labels": ["BPU"]
  },

  "H": {
    "conversational_markers": [],
    "business_labels": ["BTR"]
  },

  "I": {
    "conversational_markers": [],
    "business_labels": ["BFR"]
  },

  "J": {
    "conversational_markers": [],
    "business_labels": ["BNW"]
  },

  "K": {
    "conversational_markers": [],
    "business_labels": ["GENQ"]
  },

  "L": {
    "conversational_markers": [],
    "business_labels": ["GRES"]
  },

  "M": {
    "conversational_markers": [],
    "business_labels": ["POLI"]
  },

  "N": {
    "conversational_markers": [],
    "business_labels": ["HOLD"]
  },

  "O": {
    "conversational_markers": [],
    "business_labels": ["META"]
  },
  "P": {
    "conversational_markers": [],
    "business_labels": ["NOISE"]
  },

  "Q": {
    "conversational_markers": [],
    "business_labels": ["OFFT"]
  },

  "R": {
    "conversational_markers": [],
    "business_labels": ["ERR"]
  },

  "S": {
    "conversational_markers": ["FRU","ANX","DIS","POS","THK"],
    "business_labels": []
  },

  "T": {
    "conversational_markers": ["DEC","HES","SEC","CLM"],
    "business_labels": []
  },

  "U": {
    "conversational_markers": ["INF","QUE","ACK","AFF"],
    "business_labels": []
  },

  "V": {
    "conversational_markers": ["EMP","PRO","OFF","REP"],
    "business_labels": []
  },

  "W": {
    "conversational_markers": ["ESL","NEG","SWI"],
    "business_labels": []
  },

  "X": {
    "conversational_markers": ["CH0","CH1","CH2","CH3","CH4"],
    "business_labels": []
  }
}


# paths
# transcript_dict = json.loads(row[3])  # enter your path here
# preprocessed_data = [v for k, v in transcript_dict.items()]
# print(preprocessed_data)

# conversation = json.loads(row[0])  # enter your path
# """
# turns = [
#     {"turn": "Delivery was late", "conv_marker": "complaint", "business_label": "delivery"},
#     {"turn": "Can you check my order?", "conv_marker": "question", "business_label": "delivery"},
#     {"turn": "I want a refund", "conv_marker": "request", "business_label": "refund"},
# ] 
# # this should be the format of turns to run flows function. """



# span

def get_span_indices(turn_list, threshold, top_k):
    # 1. Find indices where causal_score > threshold
    above = [i for i, t in enumerate(turn_list) if t["causal_score"] > threshold]

    # Case A: if some values exceed threshold → return them
    if above:
        return above

    # Case B: none exceed threshold → take top_k highest
    # Create list: (index, causal_score)
    scored = [(i, t["causal_score"]) for i, t in enumerate(turn_list)]

    # Sort by score descending and take top_k
    top_k_indices = sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]

    # Return only the indices
    indices = [i for i, score in top_k_indices]

    lis = []
    for i in indices:
      lis.append(i-1) if i-1 >= 0 else None
      lis.append(i)
      lis.append(i+1) if i+1 < len(turn_list) else None

    span_index = list(lis)
    return span_index

def get_span_turns(span_index, preprocessed):
    span = []
    for group in span_index:           # group is a list of indices
        turns = [{"turn_idx":i, "turn":preprocessed[i]["turn"],"causal_score": preprocessed[i]["causal_score"],"turn_business_label": preprocessed[i]["business_label"], "turn_conv_marker":preprocessed[i]["conversational_marker"]} for i in group]
        span.append(turns)
    return span

def group_consecutive(nums):
    if not nums:
        return []

    nums = sorted(set(nums))  # ensure sorted
    groups = [[nums[0]]]

    for n in nums[1:]:
        # If current number continues the previous sequence (including duplicates)
        if n == groups[-1][-1] or n == groups[-1][-1] + 1:
            groups[-1].append(n)
        else:
            groups.append([n])
    groups = [[str(x) for x in group] for group in groups]

    return groups


# temporal

def get_sentiment_vector(transcript_dict):

    # Sort transcript keys numerically: "0","1","2",... → 0,1,2,…
    sorted_items = sorted(transcript_dict.items(), key=lambda x: int(x[0]))

    # Extract sentiment_score for each turn
    sentiment_vector = [item["sentiment_score"] for _, item in sorted_items]

    return sentiment_vector


# flows

def map_classes_to_turns(turns_json, classes):
    turns = turns_json

    # Output container: class_name → list of matched turns
    class_to_turns = {cls: [] for cls in classes.keys()}

    for idx, turn in turns.items():

        # turn markers & labels
        turn_markers = {turn["conversational_marker"]}
        turn_blabels = {turn["business_label"]}

        # find which classes this turn belongs to
        for class_name, rules in classes.items():
            class_markers = set(rules["conversational_markers"])
            class_blabels = set(rules["business_labels"])

            # match condition
            if turn_markers & class_markers or turn_blabels & class_blabels:
                class_to_turns[class_name].append({
                    "turn_idx": idx,
                    "turn_text": turn["turn"],
                    "turn_conv_marker": list(turn_markers),
                    "turn_business_label": list(turn_blabels),
                    "causal_score": turn["causal_score"]
                })

    # remove classes that have zero matched turns
    class_to_turns = {cls: tlist for cls, tlist in class_to_turns.items() if tlist}

    return class_to_turns


input_csv =  os.getenv("DATASET_PATH")
output_csv = os.getenv("DATASET_PATH")

rows = []

with open(input_csv, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    transcripts_list = list(reader)
i = 0
for row in transcripts_list:
    print(i)
    i+=1
    conv = json.loads(row["transcript"]) if isinstance(row["transcript"], str) else row["transcript"]    # transcript ID from CSV

    data = row  # lookup its data structure

    # Compute span
    span_idx = get_span_indices(list(json.loads(data["labels"]).values()), threshold=80, top_k=3)
    span_group = group_consecutive(span_idx)
    span = get_span_turns(span_group, json.loads(data["labels"]))

    # Compute sentiment vector
    sent_vec = get_sentiment_vector(json.loads(data["labels"]))

    # Compute flows
    mapped = map_classes_to_turns(json.loads(data["labels"]), classes)

    # Structure to store
    info = {
        "spans": span,
        "flows": mapped,
        "temporal_vector": sent_vec
    }

    row["analysis"] = json.dumps(info)

    rows.append(row)


# Write CSV
with open(input_csv
          , "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=['transcript', 'metadata', 'inferenced_metadata','labels', 'analysis'])  # change column names
    writer.writeheader()
    writer.writerows(rows)