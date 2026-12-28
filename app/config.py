"""Shared configuration for the AI Complaint Reader.

All defaults work offline on a local laptop using Ollama and qwen2.5:3b.
No secrets, API keys, or external services are used anywhere.
"""
from pathlib import Path

# Project root: Task-1-AI-Complaint-Reader/
BASE_DIR = Path(__file__).resolve().parent.parent
FILES_DIR = BASE_DIR / "files"
FRAUD_TYPES_PATH = FILES_DIR / "fraud_types.json"
DEFAULT_COMPLAINTS_PATH = FILES_DIR / "complaints.jsonl"

# SQLite database path (only confirmed complaints are saved here)
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "complaints.db"

# Local Ollama settings — ONLY qwen2.5:3b is allowed by the task rules
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
MODEL_NAME = "qwen2.5:3b"

# Reasonable timeout per complaint on a laptop CPU (seconds)
DEFAULT_TIMEOUT_SECONDS = 90

# The required output fields in exact order
OUTPUT_FIELDS = (
    "id",
    "fraud_type",
    "money_lost",
    "amount_lost",
    "incident_date",
    "suspect_phones",
    "suspect_accounts",
    "needs_review",
    "evidence",
)

# Fields scored by files/score.py
SCORED_FIELDS = (
    "fraud_type",
    "money_lost",
    "amount_lost",
    "incident_date",
    "suspect_phones",
    "suspect_accounts",
)
