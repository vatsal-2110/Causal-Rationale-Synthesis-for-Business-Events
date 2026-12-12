import torch

if torch.cuda.is_available():
    DEFAULT_DEVICE = "cuda"
else:
    DEFAULT_DEVICE = "cpu"

DEFAULT_CSV_FILE = "data/final_trial.csv"
DEFAULT_FAISS_PATH = "data/faiss-chunk-embed/faiss_persist"
DEFAULT_FAISS_INDEX_FILE = "faiss.index"
DEFAULT_EMBED_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_MODEL_NAME = "gpt-5"  # or "gpt-4", etc.

DEFAULT_JUDGE_MODEL="gpt-5"

# MMR and reranking parameters
DEFAULT_MMR_K = 20
DEFAULT_MMR_FETCH = 100
DEFAULT_LAMBDA_MULT = 0.7