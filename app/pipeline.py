"""End-to-end complaint reading pipeline: extract (Ollama) -> validate (Python).

This module deliberately ignores any `expected` key that might exist in input data.
"""
from __future__ import annotations

from typing import Any

from app.config import DEFAULT_TIMEOUT_SECONDS
from app.extractor import call_ollama
from app.validator import validate_extraction


def process_complaint(
    complaint_text: str,
    reported_on: str,
    complaint_id: str = "WEB-TEMP",
    prompt_mode: str = "few_shot",
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    temperature: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full extraction + validation pipeline for a single complaint.

    Always returns a dictionary containing a valid, schema-compliant `result`
    even if Ollama is stopped, times out, or returns broken text.
    """
    model_reply = call_ollama(
        complaint_text=complaint_text,
        reported_on=reported_on,
        prompt_mode=prompt_mode,
        timeout=timeout,
        temperature=temperature,
        seed=seed,
    )

    model_error = None
    if not model_reply.ok:
        model_error = f"{model_reply.error_type}: {model_reply.error_message}"

    validated = validate_extraction(
        complaint_id=complaint_id,
        complaint_text=complaint_text,
        reported_on=reported_on,
        raw_model_output=model_reply.parsed if model_reply.ok else None,
        model_error=model_error,
    )

    return {
        "result": validated["result"],
        "review_reasons": validated["review_reasons"],
        "rejected_values": validated["rejected_values"],
        "injection_detected": validated["injection_detected"],
        "model_ok": model_reply.ok,
        "error_type": model_reply.error_type,
        "error_message": model_reply.error_message,
        "duration_seconds": model_reply.duration_seconds,
        "raw_model_text": model_reply.raw_text,
    }
