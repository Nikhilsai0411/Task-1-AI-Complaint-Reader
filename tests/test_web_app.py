"""Tests for FastAPI endpoints and SQLite persistence (using a temporary test DB)."""
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main as app_main
from app.database import init_db
from app.extractor import ModelCallResult


def _make_client(tmp_path: Path) -> TestClient:
    test_db = tmp_path / "test_complaints.db"
    init_db(test_db)
    app_main.DB_PATH = test_db
    return TestClient(app_main.app)


def test_read_does_not_save_and_confirm_saves_with_changed_fields(tmp_path: Path):
    client = _make_client(tmp_path)
    fake_model = ModelCallResult(
        ok=True,
        parsed={
            "fraud_type": "FAKE_LINK",
            "money_lost": True,
            "amount_lost": 12000,
            "incident_date": "2025-03-11",
            "suspect_phones": [],
            "suspect_accounts": [],
            "evidence": {
                "fraud_type": "clicked link",
                "money_lost": "lost Rs 12,000",
                "amount_lost": "Rs 12,000",
                "incident_date": "Yesterday",
            },
        },
        duration_seconds=1.5,
    )

    with patch("app.pipeline.call_ollama", return_value=fake_model):
        read_res = client.post(
            "/api/read",
            json={
                "complaint_text": "Yesterday I clicked link and lost Rs 12,000.",
                "reported_on": "2025-03-12",
            },
        )
    assert read_res.status_code == 200
    payload = read_res.json()
    assert payload["result"]["fraud_type"] == "FAKE_LINK"
    assert payload["model_ok"] is True

    # Crucial requirement: reading alone MUST NOT save anything!
    assert client.get("/api/confirmed").json()["records"] == []

    # Simulate officer pressing Confirm after editing fraud_type and amount_lost
    confirmed = dict(payload["result"])
    confirmed["fraud_type"] = "FAKE_CALL"
    confirmed["amount_lost"] = 15000

    save_res = client.post(
        "/api/confirm",
        json={
            "complaint_text": payload["complaint_text"],
            "reported_on": payload["reported_on"],
            "ai_suggestion": payload["result"],
            "confirmed_values": confirmed,
        },
    )
    assert save_res.status_code == 200
    records = client.get("/api/confirmed").json()["records"]
    assert len(records) == 1
    assert sorted(records[0]["changed_fields"]) == ["amount_lost", "fraud_type"]
    assert records[0]["confirmed_values"]["amount_lost"] == 15000


def test_ollama_offline_shows_clear_notice_and_saves_nothing(tmp_path: Path):
    client = _make_client(tmp_path)
    offline = ModelCallResult(ok=False, error_type="unavailable", error_message="Connection refused")

    with patch("app.pipeline.call_ollama", return_value=offline):
        res = client.post(
            "/api/read",
            json={
                "complaint_text": "Fake call took my money.",
                "reported_on": "2025-03-12",
            },
        )
    assert res.status_code == 200
    data = res.json()
    assert data["model_ok"] is False
    assert data["result"]["needs_review"] is True
    assert "Ollama is offline" in data["ollama_notice"]
    assert client.get("/api/confirmed").json()["records"] == []


def test_index_page_and_fraud_types_served(tmp_path: Path):
    client = _make_client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200
    assert "AI Complaint Reader" in page.text

    ft = client.get("/api/fraud-types")
    assert ft.status_code == 200
    assert len(ft.json()["fraud_types"]) == 10


def test_confirm_rejects_invalid_fraud_type(tmp_path: Path):
    client = _make_client(tmp_path)
    res = client.post(
        "/api/confirm",
        json={
            "complaint_text": "Someone cheated me.",
            "reported_on": "2025-03-12",
            "ai_suggestion": {"fraud_type": "OTHER", "money_lost": False, "amount_lost": 0},
            "confirmed_values": {
                "fraud_type": "NOT_A_REAL_TYPE",
                "money_lost": False,
                "amount_lost": 0,
            },
        },
    )
    assert res.status_code == 400
    assert client.get("/api/confirmed").json()["records"] == []
