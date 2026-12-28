"""Run a reproducible evaluation experiment on files/complaints.jsonl using ONLY qwen2.5:3b.

Usage examples (from Task-1-AI-Complaint-Reader/):
  python experiments/run_experiment.py --name 00_baseline --mode baseline --raw
  python experiments/run_experiment.py --name 01_detailed_rules --mode detailed_rules --raw
  python experiments/run_experiment.py --name 02_few_shot --mode few_shot --raw
  python experiments/run_experiment.py --name 03_high_temp --mode few_shot_high_temp --raw
  python experiments/run_experiment.py --name 04_few_shot_schema --mode few_shot_schema --raw
  python experiments/run_experiment.py --name 05_final_validated --mode few_shot --validated
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DEFAULT_COMPLAINTS_PATH, OUTPUT_FIELDS
from app.extractor import call_ollama


def raw_fallback(complaint_id: str) -> dict:
    return {
        "id": complaint_id,
        "fraud_type": "OTHER",
        "money_lost": False,
        "amount_lost": 0,
        "incident_date": None,
        "suspect_phones": [],
        "suspect_accounts": [],
        "needs_review": True,
        "evidence": {},
    }


def normalize_raw(complaint_id: str, parsed: dict | None) -> dict:
    """Keep the raw model output mostly untouched so prompt experiments stay honest."""
    if parsed is None:
        return raw_fallback(complaint_id)
    row = {
        "id": complaint_id,
        "fraud_type": parsed.get("fraud_type", "OTHER"),
        "money_lost": parsed.get("money_lost", False),
        "amount_lost": parsed.get("amount_lost", 0),
        "incident_date": parsed.get("incident_date"),
        "suspect_phones": parsed.get("suspect_phones", []),
        "suspect_accounts": parsed.get("suspect_accounts", []),
        "needs_review": bool(parsed.get("needs_review", False)),
        "evidence": parsed.get("evidence", {}) if isinstance(parsed.get("evidence"), dict) else {},
    }
    return {field: row[field] for field in OUTPUT_FIELDS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--mode", default="baseline")
    parser.add_argument("--raw", action="store_true", help="Skip Python post-checks (measure raw prompt only)")
    parser.add_argument("--validated", action="store_true", help="Use full extraction + validation pipeline")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--input", default=str(DEFAULT_COMPLAINTS_PATH))
    args = parser.parse_args()

    out_dir = ROOT / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{args.name}.jsonl"
    raw_dump = out_dir / f"{args.name}.raw.jsonl"
    meta_json = out_dir / f"{args.name}.meta.json"

    complaints = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                obj = json.loads(line)
                # NEVER pass `expected` into extraction!
                complaints.append(
                    {
                        "id": obj["id"],
                        "reported_on": obj["reported_on"],
                        "text": obj["text"],
                    }
                )
    if args.limit > 0:
        complaints = complaints[: args.limit]

    process_fn = None
    if args.validated:
        from app.pipeline import process_complaint

        process_fn = process_complaint

    timings: list[float] = []
    errors = 0
    started_all = time.perf_counter()

    with (
        open(out_jsonl, "w", encoding="utf-8") as out_f,
        open(raw_dump, "w", encoding="utf-8") as raw_f,
    ):
        for idx, item in enumerate(complaints, start=1):
            t0 = time.perf_counter()
            if process_fn is not None:
                res = process_fn(
                    complaint_text=item["text"],
                    reported_on=item["reported_on"],
                    complaint_id=item["id"],
                    prompt_mode=args.mode,
                    temperature=args.temperature,
                    seed=args.seed,
                )
                row = res["result"]
                elapsed = res["duration_seconds"]
                raw_entry = {
                    "id": item["id"],
                    "duration_seconds": round(elapsed, 3),
                    "model_ok": res["model_ok"],
                    "error_type": res["error_type"],
                    "review_reasons": res["review_reasons"],
                    "raw_model_text": res["raw_model_text"],
                }
                if not res["model_ok"]:
                    errors += 1
            else:
                call = call_ollama(
                    complaint_text=item["text"],
                    reported_on=item["reported_on"],
                    prompt_mode=args.mode,
                    temperature=args.temperature,
                    seed=args.seed,
                )
                elapsed = call.duration_seconds
                row = normalize_raw(item["id"], call.parsed)
                raw_entry = {
                    "id": item["id"],
                    "duration_seconds": round(elapsed, 3),
                    "model_ok": call.ok,
                    "error_type": call.error_type,
                    "raw_model_text": call.raw_text,
                }
                if not call.ok:
                    errors += 1

            wall = time.perf_counter() - t0
            timings.append(wall)
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw_f.write(json.dumps(raw_entry, ensure_ascii=False) + "\n")
            print(f"[{idx:02d}/{len(complaints)}] {item['id']} ({wall:.1f}s) -> {row['fraud_type']} lost={row['money_lost']} amt={row['amount_lost']} date={row['incident_date']}", flush=True)

    total_wall = time.perf_counter() - started_all
    avg_s = sum(timings) / len(timings) if timings else 0.0

    # Run the supplied score.py unchanged
    score_proc = subprocess.run(
        [sys.executable, str(ROOT / "files" / "score.py"), "--gold", args.input, "--pred", str(out_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    print("\n--- score.py output ---")
    print(score_proc.stdout.strip())
    if score_proc.stderr:
        print("STDERR:", score_proc.stderr.strip())
    print(f"Total time: {total_wall:.1f}s | Average per complaint: {avg_s:.2f}s | Model errors: {errors}")

    meta = {
        "name": args.name,
        "mode": args.mode,
        "validated": bool(args.validated),
        "temperature": args.temperature,
        "seed": args.seed,
        "count": len(complaints),
        "model_errors": errors,
        "total_seconds": round(total_wall, 2),
        "avg_seconds": round(avg_s, 2),
        "score_output": score_proc.stdout.strip(),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
