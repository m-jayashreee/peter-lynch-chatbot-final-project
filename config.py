import os

# Base directory (where this file lives)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Paths ---
DATA_DIR = os.path.join(BASE_DIR, "data")
PDF_PATH = os.path.join(DATA_DIR, "All-Berkshire-Hathaway-Letters.pdf")
CSV_FILES = [
    os.path.join(DATA_DIR, f) for f in [
        "Peter_Lynch_Dataset_Clean.csv",
    ]
]
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# --- Chunking ---
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 200     # overlap between consecutive chunks

# --- Embedding model ---
EMBEDDING_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"

# --- Generation model ---
# --- Generation model ---
CLAUDE_MODEL = "claude-haiku-5-5"   # needs ANTHROPIC_API_KEY in .env
MAX_TOKENS = 1024                    # max length of each answer
# --- Retrieval ---
TOP_K = 5               # number of chunks to retrieve from FAISS

# --- Citations ---
ENABLE_CITATIONS = True   # inline [1], [2] markers in answers; set False to disable

# --- UI ---
APP_TITLE = "Peter Lynch Knowledge Base"