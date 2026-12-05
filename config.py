import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "company_policy.pdf"

CHUNKS_PATH = BASE_DIR / "chunks.json"
DATABASE_PDF_PATH = BASE_DIR / "enterprise_hr_operations.pdf"

DATABASE_CHUNKS_PATH = BASE_DIR / "database_chunks.json"

EMBEDDING_MODEL = "gemini-embedding-2"

LLM_MODEL = "gemini-3.6-flash"

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found.")

client = genai.Client(api_key=API_KEY)