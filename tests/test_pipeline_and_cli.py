"""Mocked tests for the extraction pipeline and CLI (read_complaints.py).

These tests mock Ollama calls so they run fast and deterministically.
Real Ollama evaluation results are measured separately and recorded in RESULTS.md.
"""
import json
from pathlib import Path
from unittest.mock import patch

from app.extractor import ModelCallResult
from app.pipeline import process_complaint
import read_complaints


def test_pipeline_handles_ollama_unavailable():
    with patch(
        "app.pipeline.call_ollama",
        return_value=ModelCallResult(ok=False, error_type="unavailable", error_message="Connection refused"),
    ):
        outcome = process_complaint("Someone cheated me.", "2025-03-10", complaint_id="C900")
    assert outcome["model_ok"] is False
    assert outcome["error_type"] == "unavailable"
    row = outcome["result"]
    assert row["id"] == "C900"
    assert row["fraud_type"] == "OTHER"
    assert row["money_lost"] is False
    assert row["amount_lost"] == 0
    assert row["incident_date"] is None
    assert row["suspect_phones"] == []
    assert row["suspect_accounts"] == []
    assert row["needs_review"] is True
    assert row["evidence"] == {}


def test_pipeline_handles_timeout():
    with patch(
        "app.pipeline.call_ollama",
        return_value=ModelCallResult(ok=False, error_type="timeout", error_message="timed out"),
    ):
        outcome = process_complaint("Someone cheated me.", "2025-03-10", complaint_id="C901", timeout=5)
    assert outcome["model_ok"] is False
    assert outcome["error_type"] == "timeout"
    assert outcome["result"]["needs_review"] is True


def test_pipeline_handles_malformed_model_json():
    with patch(
        "app.pipeline.call_ollama",
        return_value=ModelCallResult(
            ok=False,
            raw_text="Sorry, I cannot output JSON today {{{",
            error_type="invalid_json",
            error_message="Model output was not a valid JSON object.",
        ),
    ):
        outcome = process_complaint("Lost money after fake call.", "2025-03-10", complaint_id="C902")
    assert outcome["model_ok"] is False
    assert outcome["result"]["needs_review"] is True
    assert outcome["result"]["fraud_type"] == "OTHER"


def test_cli_works_without_expected_field(tmp_path: Path):
    inp = tmp_path / "unlabeled.jsonl"
    out = tmp_path / "preds.jsonl"
    rows = [
        {
            "id": "U001",
            "reported_on": "2025-05-10",
            "text": "On 09/05/2025 I got a fake bank call from 9888811111 and lost Rs 10,000.",
        },
        {
            "id": "U002",
            "reported_on": "2025-05-10",
            "text": "Someone hacked my email yesterday. No money lost.",
        },
    ]
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    fake_replies = [
        ModelCallResult(
            ok=True,
            parsed={
                "fraud_type": "FAKE_CALL",
                "money_lost": True,
                "amount_lost": 10000,
                "incident_date": "2025-05-09",
                "suspect_phones": ["9888811111"],
                "suspect_accounts": [],
                "evidence": {
                    "fraud_type": "fake bank call",
                    "money_lost": "lost Rs 10,000",
                    "amount_lost": "Rs 10,000",
                    "incident_date": "On 09/05/2025",
                    "suspect_phones": "9888811111",
                },
            },
        ),
        ModelCallResult(
            ok=True,
            parsed={
                "fraud_type": "ACCOUNT_HACK",
                "money_lost": False,
                "amount_lost": 0,
                "incident_date": "2025-05-09",
                "suspect_phones": [],
                "suspect_accounts": [],
                "evidence": {
                    "fraud_type": "hacked my email",
                    "money_lost": "No money lost",
                    "incident_date": "yesterday",
                },
            },
        ),
    ]

    with patch("app.pipeline.call_ollama", side_effect=fake_replies):
        exit_code = read_complaints.main(["--file", str(inp), "--out", str(out), "--quiet"])

    assert exit_code == 0
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == "U001"
    assert lines[0]["suspect_phones"] == ["9888811111"]
    assert lines[1]["id"] == "U002"
    assert lines[1]["money_lost"] is False
    assert lines[1]["incident_date"] == "2025-05-09"
