"""FastAPI backend for the Offline AI Complaint Reader (Task 1).

Endpoints:
- GET  /                   -> Serves the plain HTML/CSS/JS officer web page.
- GET  /api/health         -> Checks whether local Ollama and qwen2.5:3b are ready.
- GET  /api/fraud-types    -> Returns the 10 allowed fraud types from fraud_types.json.
- POST /api/read           -> Calls Ollama + Python validator. DOES NOT save to database!
- POST /api/confirm        -> Saves an officer-confirmed complaint to SQLite.
- GET  /api/confirmed      -> Lists all confirmed complaints and changed fields.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import DB_PATH, DEFAULT_TIMEOUT_SECONDS, MODEL_NAME
from app.database import init_db, list_confirmed_complaints, save_confirmed_complaint
from app.extractor import ALLOWED_FRAUD_CODES, FRAUD_TYPES, check_ollama_status
from app.pipeline import process_complaint

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(DB_PATH)
    yield


app = FastAPI(
    title="AI Complaint Reader",
    description="Offline cybercrime complaint assistant powered by local Ollama (qwen2.5:3b).",
    version="1.0.0",
    lifespan=lifespan,
)


class ReadRequest(BaseModel):
    complaint_text: str = Field(..., min_length=1, description="Raw fraud complaint text")
    reported_on: str = Field(..., min_length=8, description="Date reported (YYYY-MM-DD)")
    timeout: int = Field(default=DEFAULT_TIMEOUT_SECONDS, ge=5, le=300)


class ConfirmedValues(BaseModel):
    fraud_type: str
    money_lost: bool
    amount_lost: int | None = None
    incident_date: str | None = None
    suspect_phones: list[str] = Field(default_factory=list)
    suspect_accounts: list[str] = Field(default_factory=list)
    needs_review: bool = False
    evidence: dict[str, str] = Field(default_factory=dict)


class ConfirmRequest(BaseModel):
    complaint_text: str = Field(..., min_length=1)
    reported_on: str = Field(..., min_length=8)
    ai_suggestion: dict[str, Any]
    confirmed_values: ConfirmedValues


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Frontend index.html is missing.")
    return FileResponse(index_path)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return check_ollama_status()


@app.get("/api/fraud-types")
def api_fraud_types() -> dict[str, Any]:
    return {"fraud_types": FRAUD_TYPES, "model": MODEL_NAME}


@app.post("/api/read")
def api_read(payload: ReadRequest) -> dict[str, Any]:
    """Extract & validate complaint details without persisting anything."""
    text = payload.complaint_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Complaint text cannot be empty.")

    outcome = process_complaint(
        complaint_text=text,
        reported_on=payload.reported_on.strip(),
        complaint_id="DRAFT",
        timeout=payload.timeout,
    )

    ollama_notice = None
    if not outcome["model_ok"]:
        if outcome["error_type"] == "unavailable":
            ollama_notice = (
                f"Ollama is offline or unreachable. Start Ollama and ensure '{MODEL_NAME}' is pulled. "
                "A safe reviewable fallback is shown so you can still enter the details manually."
            )
        elif outcome["error_type"] == "timeout":
            ollama_notice = (
                f"The local model '{MODEL_NAME}' timed out after {payload.timeout}s. "
                "A safe reviewable fallback is shown."
            )
        else:
            ollama_notice = (
                f"The local model '{MODEL_NAME}' returned an error or invalid output "
                f"({outcome['error_type']}). A safe reviewable fallback is shown."
            )

    return {
        "complaint_text": text,
        "reported_on": payload.reported_on.strip(),
        "result": outcome["result"],
        "review_reasons": outcome["review_reasons"],
        "rejected_values": outcome["rejected_values"],
        "injection_detected": outcome["injection_detected"],
        "model_ok": outcome["model_ok"],
        "error_type": outcome["error_type"],
        "ollama_notice": ollama_notice,
        "duration_seconds": round(outcome["duration_seconds"], 2),
        "model": MODEL_NAME,
    }


@app.post("/api/confirm")
def api_confirm(payload: ConfirmRequest) -> dict[str, Any]:
    """Save an officer-confirmed complaint to SQLite."""
    values = payload.confirmed_values.model_dump()
    if values["fraud_type"] not in ALLOWED_FRAUD_CODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid fraud_type '{values['fraud_type']}'. Must be one of {list(ALLOWED_FRAUD_CODES)}.",
        )
    if not values["money_lost"]:
        values["amount_lost"] = 0
    elif values["amount_lost"] is not None and values["amount_lost"] < 0:
        raise HTTPException(status_code=400, detail="amount_lost cannot be negative.")

    if values["incident_date"] == "":
        values["incident_date"] = None

    values["suspect_phones"] = [p.strip() for p in values["suspect_phones"] if p.strip()]
    values["suspect_accounts"] = [a.strip() for a in values["suspect_accounts"] if a.strip()]

    saved = save_confirmed_complaint(
        complaint_text=payload.complaint_text.strip(),
        reported_on=payload.reported_on.strip(),
        ai_suggestion=payload.ai_suggestion,
        confirmed_values=values,
        db_path=DB_PATH,
    )
    return {"saved": True, "record": saved}


@app.get("/api/confirmed")
def api_confirmed() -> dict[str, Any]:
    """Return all confirmed complaints, newest first."""
    return {"records": list_confirmed_complaints(db_path=DB_PATH)}
