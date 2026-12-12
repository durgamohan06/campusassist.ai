
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

DOCUMENTS_DIR = ROOT_DIR / "data" / "raw" / "documents"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

CLEAN_DOCUMENTS_PATH = (
    PROCESSED_DIR / "clean_documents.jsonl"
)

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"

VECTOR_STORE_DIR = ROOT_DIR / "vector_store"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

CHUNK_SIZE = 500

CHUNK_OVERLAP = 80

TOP_K = 5

# Initial cosine distance threshold
DISTANCE_THRESHOLD = 0.65

CHROMA_COLLECTION_NAME = "campusassist_knowledge"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
