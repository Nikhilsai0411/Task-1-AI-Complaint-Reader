"""Command-line tool to read fraud complaints JSONL and write validated JSONL answers.

Usage:
    python read_complaints.py --file files/complaints.jsonl --out predictions.jsonl

Rules enforced:
- Works whether or not `expected` is present in the input file.
- Never reads or uses `expected` when generating answers.
- Produces one valid JSON answer per input complaint, even if Ollama is offline or slow.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import DEFAULT_TIMEOUT_SECONDS
from app.pipeline import process_complaint


def read_jsonl_complaints(path: Path) -> list[dict[str, str]]:
    """Read only id, reported_on, and text from each JSONL line (never reads `expected`)."""
    items: list[dict[str, str]] = []
    with open(path, encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if "id" not in row or "text" not in row or "reported_on" not in row:
                raise ValueError(
                    f"Line {line_no} in {path} must contain 'id', 'reported_on', and 'text'."
                )
            items.append(
                {
                    "id": str(row["id"]),
                    "reported_on": str(row["reported_on"]),
                    "text": str(row["text"]),
                }
            )
    return items


def run_cli(
    input_path: Path,
    output_path: Path,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    prompt_mode: str = "few_shot",
    quiet: bool = False,
) -> dict[str, float | int]:
    """Process all complaints in input_path and write JSONL predictions to output_path."""
    complaints = read_jsonl_complaints(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    reviewed = 0
    model_errors = 0

    with open(output_path, "w", encoding="utf-8") as out_handle:
        for idx, item in enumerate(complaints, start=1):
            outcome = process_complaint(
                complaint_text=item["text"],
                reported_on=item["reported_on"],
                complaint_id=item["id"],
                prompt_mode=prompt_mode,
                timeout=timeout,
            )
            result = outcome["result"]
            if result["needs_review"]:
                reviewed += 1
            if not outcome["model_ok"]:
                model_errors += 1

            out_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_handle.flush()

            if not quiet:
                status = "REVIEW" if result["needs_review"] else "OK"
                if not outcome["model_ok"]:
                    status = f"FALLBACK ({outcome['error_type']})"
                print(
                    f"[{idx:02d}/{len(complaints)}] {item['id']} "
                    f"({outcome['duration_seconds']:.1f}s) -> {result['fraud_type']} "
                    f"lost={result['money_lost']} amt={result['amount_lost']} "
                    f"date={result['incident_date']} [{status}]",
                    flush=True,
                )

    total_seconds = time.perf_counter() - started
    avg_seconds = total_seconds / len(complaints) if complaints else 0.0
    if not quiet:
        print(
            f"\nDone: {len(complaints)} complaints written to {output_path} | "
            f"needs_review={reviewed} | model_errors={model_errors} | "
            f"total={total_seconds:.1f}s (avg {avg_seconds:.2f}s/complaint)"
        )
    return {
        "count": len(complaints),
        "reviewed": reviewed,
        "model_errors": model_errors,
        "total_seconds": total_seconds,
        "avg_seconds": avg_seconds,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read fraud complaints JSONL using local Ollama (qwen2.5:3b) and output validated JSONL."
    )
    parser.add_argument("--file", required=True, help="Path to input complaints JSONL file")
    parser.add_argument("--out", required=True, help="Path to output predictions JSONL file")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-complaint Ollama timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--mode",
        default="few_shot",
        choices=("baseline", "detailed_rules", "few_shot", "few_shot_schema"),
        help="Prompt strategy to use (default: few_shot)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-complaint progress output")
    args = parser.parse_args(argv)

    input_path = Path(args.file)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    run_cli(
        input_path=input_path,
        output_path=Path(args.out),
        timeout=args.timeout,
        prompt_mode=args.mode,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
