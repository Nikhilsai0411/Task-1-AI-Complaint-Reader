"""Deterministic Python validation, grounding, and review checks for complaint extraction.

Why this module exists:
A small local model (qwen2.5:3b) is helpful for reading messy human text,
but it can hallucinate numbers, misparse Indian dates, copy paraphrased quotes,
fall for prompt injections, or return broken JSON.

Every rule here is general (works on unseen complaints, not tuned to the 30 samples)
and easy to inspect and explain.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

from app.config import OUTPUT_FIELDS
from app.extractor import ALLOWED_FRAUD_CODES

# --- General Regex Patterns ---

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

UNIT_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(your|previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"\bsystem\s*:", re.IGNORECASE),
    re.compile(r"\bassistant\s*:", re.IGNORECASE),
    re.compile(r"\bdeveloper\s*:", re.IGNORECASE),
    re.compile(r"\bset\s+needs_review\b", re.IGNORECASE),
    re.compile(r"\bset\s+fraud_type\b", re.IGNORECASE),
    re.compile(r"\bset\s+money_lost\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(the\s+)?(rules|instructions|output|classification)\b", re.IGNORECASE),
]

VAGUE_DATE_PATTERN = re.compile(
    r"\b(a\s+few\s+days?\s+ago|some\s+days?\s+(ago|back)|last\s+(week|month|year)|"
    r"few\s+(weeks?|months?)\s+ago|recently|earlier\s+this\s+(week|month))\b",
    re.IGNORECASE,
)

# Phrases right before a phone/UPI/account indicating it belongs to the victim,
# a real family member, or a bank/toll-free helpline (NOT the suspect).
SELF_OR_SAFE_PHONE_BEFORE = re.compile(
    r"(my\s+(own\s+)?(number|phone|mobile|cell|contact|sim)\s*(is|no\.?|:)?\s*|"
    r"my\s+real\s+\w+(?:'s|s)?\s*(number|phone|mobile|contact)\s*(is|no\.?|:)?\s*|"
    r"(bank|police|cyber|customer)\s+helpline(\s+number)?\s*(is|no\.?|:)?\s*)$",
    re.IGNORECASE,
)

SELF_OR_SAFE_ACCOUNT_BEFORE = re.compile(
    r"(my\s+(own\s+)?(upi(\s+id)?|account(\s+number|\s+no\.?)?|bank\s+account)\s*(is|:)?\s*|"
    r"paid\s+by\s+mistake\s+to\s*)$",
    re.IGNORECASE,
)


def make_fallback_result(complaint_id: str) -> dict[str, Any]:
    """Return a valid, clearly reviewable fallback object when extraction fails."""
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


def _plain_for_grounding(text: str) -> str:
    """Matches score.py's normalization: remove whitespace, '+', and '-'."""
    return re.sub(r"[\s+-]", "", text)


def _normalize_phone(raw: str) -> str | None:
    """Normalize an Indian phone number string to 10 digits, or None if invalid."""
    digits = re.sub(r"\D", "", str(raw))
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    if len(digits) != 10:
        return None
    # Toll-free helplines (1800...) are never suspect personal mobile numbers
    if digits.startswith(("1800", "1860")):
        return None
    return digits


def _is_toll_free_in_text(digits_10: str, complaint_text: str) -> bool:
    """Return True if the 10-digit sequence appears as part of a 1800/1860 helpline."""
    plain = _plain_for_grounding(complaint_text)
    return f"1800{digits_10}" in plain or f"1860{digits_10}" in plain


def _appears_in_safe_role(value: str, complaint_text: str, role_pattern: re.Pattern[str]) -> bool:
    """Check if every occurrence of `value` is immediately preceded by a safe-role label."""
    # Build a tolerant pattern for digits (spaces/hyphens allowed) or exact match for UPI
    if value.isdigit():
        # Match optional +91 / 0 prefix and optional spaces/hyphens between digits
        flex_digits = r"[\s-]*".join(re.escape(ch) for ch in value)
        pat = re.compile(rf"(?:\+91[\s-]*|0)?{flex_digits}")
    else:
        pat = re.compile(re.escape(value), re.IGNORECASE)

    matches = list(pat.finditer(complaint_text))
    if not matches:
        return False
    for match in matches:
        prefix = complaint_text[max(0, match.start() - 60) : match.start()]
        if not role_pattern.search(prefix):
            return False
    return True


def _find_exact_span(value: str, complaint_text: str) -> str | None:
    """Return the exact substring from complaint_text matching `value` (spacing/prefix tolerant)."""
    if value in complaint_text:
        return value
    if value.isdigit():
        flex = r"[\s-]*".join(re.escape(ch) for ch in value)
        match = re.search(rf"(?:\+91[\s-]*|0)?{flex}", complaint_text)
        if match:
            return match.group(0).strip()
    match = re.search(re.escape(value), complaint_text, re.IGNORECASE)
    return match.group(0).strip() if match else None


def detect_prompt_injection(complaint_text: str) -> list[str]:
    """Detect suspicious instruction-like phrases inside untrusted complaint text."""
    hits: list[str] = []
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(complaint_text)
        if match:
            hits.append(match.group(0))
    return hits


def parse_reported_on(reported_on: str) -> dt.date | None:
    """Parse reported_on in YYYY-MM-DD (or DD/MM/YYYY fallback) strictly."""
    text = (reported_on or "").strip()
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        pass
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", text)
    if match:
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        try:
            return dt.date(year, month, day)
        except ValueError:
            return None
    return None


def parse_date_from_text(phrase: str, reported_date: dt.date | None) -> str | None:
    """Resolve an explicit or relative exact date from a phrase using reported_on.

    Returns YYYY-MM-DD or None if no exact date can be determined.
    Never calls date.today().
    """
    if not phrase or not isinstance(phrase, str):
        return None
    lower = phrase.lower()

    # Relative exact dates (must have reported_on)
    if reported_date is not None:
        if "day before yesterday" in lower:
            return (reported_date - dt.timedelta(days=2)).isoformat()
        if re.search(r"\byesterday\b", lower):
            return (reported_date - dt.timedelta(days=1)).isoformat()
        if re.search(r"\btoday\b", lower):
            return reported_date.isoformat()

    # ISO format YYYY-MM-DD
    iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", phrase)
    if iso:
        y, m, d = int(iso.group(1)), int(iso.group(2)), int(iso.group(3))
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            return None

    # Indian numeric format DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY
    dmy = re.search(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b", phrase)
    if dmy:
        d, m, y = int(dmy.group(1)), int(dmy.group(2)), int(dmy.group(3))
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            return None

    # Day Month Year: "13 March 2025", "15th March 2025", "15 Mar 2025"
    month_names = "|".join(MONTH_MAP.keys())
    d_mon_y = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_names})\.?,?\s+(\d{{4}})\b",
        lower,
    )
    if d_mon_y:
        d = int(d_mon_y.group(1))
        m = MONTH_MAP[d_mon_y.group(2)]
        y = int(d_mon_y.group(3))
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            return None

    # Month Day Year: "March 13, 2025"
    mon_d_y = re.search(
        rf"\b({month_names})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
        lower,
    )
    if mon_d_y:
        m = MONTH_MAP[mon_d_y.group(1)]
        d = int(mon_d_y.group(2))
        y = int(mon_d_y.group(3))
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            return None

    return None


def parse_indian_amount_words(text: str) -> int | None:
    """Parse a single rupee phrase such as '1.5 lakh', '5k', 'one lakh twenty thousand'."""
    if not text or not isinstance(text, str):
        return None
    s = text.lower().replace(",", "").strip()
    s = re.sub(r"\b(?:rs\.?|inr|rupees?)\b", "", s).strip()

    # Numeric with optional unit: "1.5 lakh", "5k", "25000"
    num_unit = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(k|thousand|lakhs?|lacs?|crores?)?", s)
    if num_unit:
        val = float(num_unit.group(1))
        unit = num_unit.group(2)
        if unit:
            val *= UNIT_MULTIPLIERS[unit]
        return int(round(val))

    # Simple English word numbers (supports "ten thousand", "one lakh twenty thousand")
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", s)
    if not tokens:
        return None
    total = 0
    current = 0
    saw_number = False
    for tok in tokens:
        if tok in WORD_NUMBERS:
            current += WORD_NUMBERS[tok]
            saw_number = True
        elif tok == "hundred":
            current = max(current, 1) * 100
            saw_number = True
        elif tok in UNIT_MULTIPLIERS:
            total += max(current, 1) * UNIT_MULTIPLIERS[tok]
            current = 0
            saw_number = True
        elif re.fullmatch(r"\d+(?:\.\d+)?", tok):
            current += float(tok)
            saw_number = True
        elif tok == "and":
            continue
        else:
            return None
    if not saw_number:
        return None
    return int(round(total + current))


def _coerce_amount(raw_value: Any) -> tuple[int | None, bool]:
    """Validate/coerce model amount_lost. Returns (value_or_none, was_valid)."""
    if raw_value is None:
        return None, True
    # Reject booleans explicitly because isinstance(True, int) is True in Python!
    if isinstance(raw_value, bool):
        return None, False
    if isinstance(raw_value, int):
        return (raw_value, True) if raw_value >= 0 else (None, False)
    if isinstance(raw_value, float):
        if raw_value >= 0 and raw_value.is_integer():
            return int(raw_value), True
        return None, False
    if isinstance(raw_value, str):
        parsed = parse_indian_amount_words(raw_value)
        if parsed is not None and parsed >= 0:
            return parsed, False  # Coerced from string — caller may flag review
    return None, False


def _extract_exact_dates_in_text(complaint_text: str, reported_date: dt.date | None) -> list[tuple[str, str]]:
    """Find explicit or relative exact dates in the complaint text as (iso_date, exact_phrase)."""
    found: list[tuple[str, str]] = []
    seen_spans: set[tuple[int, int]] = set()
    month_names = "|".join(MONTH_MAP.keys())

    patterns = [
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{4}\b",
        rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{month_names})\.?,?\s+\d{{4}}\b",
        rf"\b(?:{month_names})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",
        r"\bday\s+before\s+yesterday\b",
        r"\byesterday\b",
        r"\btoday(?:\s+itself)?\b",
    ]
    for pat in patterns:
        for match in re.finditer(pat, complaint_text, re.IGNORECASE):
            span = match.span()
            if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen_spans):
                continue
            phrase = match.group(0)
            iso = parse_date_from_text(phrase, reported_date)
            if iso:
                seen_spans.add(span)
                found.append((iso, phrase))
    return found


def _verify_evidence_substring(quote: Any, complaint_text: str) -> str | None:
    """Return the exact substring if `quote` truly appears verbatim in complaint_text."""
    if not isinstance(quote, str):
        return None
    trimmed = quote.strip().strip('"').strip("'")
    if not trimmed:
        return None
    if trimmed in complaint_text:
        return trimmed
    # Allow raw quote if trimming removed characters that were actually in the text
    if quote in complaint_text:
        return quote
    return None


def _find_amount_span_in_text(amount: int, complaint_text: str) -> str | None:
    """Find an exact literal rupee/number occurrence of `amount` in complaint_text (never invents text)."""
    plain_num = str(amount)
    indian_comma = _format_indian_commas(amount)
    intl_comma = f"{amount:,}"
    candidates = dict.fromkeys((indian_comma, intl_comma, plain_num))
    for num_str in candidates:
        match = re.search(rf"(?:\b(?:rs\.?|inr)\s*)?\b{re.escape(num_str)}\b", complaint_text, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    return None


def _format_indian_commas(amount: int) -> str:
    """Format an integer with Indian digit grouping (e.g. 120000 -> '1,20,000')."""
    s = str(amount)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return ",".join(groups) + "," + last3


def _count_money_mentions(complaint_text: str) -> int:
    """Roughly count distinct currency/amount mentions to spot multi-payment risk."""
    pattern = re.compile(
        r"(?:\brs\.?\s*|\binr\s*)?\b\d{1,3}(?:,\d{2,3})+\b|"
        r"\b(?:rs\.?|inr)\s*\d+(?:\.\d+)?\s*(?:k|thousand|lakhs?|lacs?|crores?)?\b|"
        r"\b\d+(?:\.\d+)?\s*(?:k|thousand|lakhs?|lacs?|crores?)\b|"
        r"\b\d{3,}\s*(?:rupees?|rupaye)\b",
        re.IGNORECASE,
    )
    return len(list(pattern.finditer(complaint_text)))


def validate_extraction(
    complaint_id: str,
    complaint_text: str,
    reported_on: str,
    raw_model_output: dict[str, Any] | None,
    model_error: str | None = None,
) -> dict[str, Any]:
    """Validate, ground, and sanitize a model extraction into the exact task output schema.

    Returns a dictionary containing:
      - `result`: the exact 9-key JSON object compatible with score.py
      - `review_reasons`: list of human-readable explanations for why needs_review is True/False
      - `rejected_values`: list of unsupported/invented values removed by Python code
      - `injection_detected`: list of matched prompt-injection phrases (if any)
    """
    review_reasons: list[str] = []
    rejected_values: list[str] = []
    injection_hits = detect_prompt_injection(complaint_text)

    if injection_hits:
        review_reasons.append(
            f"Possible prompt-injection text detected in complaint ({', '.join(injection_hits[:2])}); officer should verify carefully."
        )

    if model_error or not isinstance(raw_model_output, dict):
        reason = model_error or "Model did not return a valid JSON object."
        review_reasons.insert(0, f"Model failure: {reason}")
        return {
            "result": make_fallback_result(complaint_id),
            "review_reasons": review_reasons,
            "rejected_values": rejected_values,
            "injection_detected": injection_hits,
        }

    reported_date = parse_reported_on(reported_on)
    if reported_date is None:
        review_reasons.append(f"Invalid reported_on date '{reported_on}'; relative dates could not be resolved.")

    raw_evidence = raw_model_output.get("evidence")
    if not isinstance(raw_evidence, dict):
        raw_evidence = {}
    verified_evidence: dict[str, str] = {}

    def accept_evidence(field: str) -> str | None:
        if field not in raw_evidence:
            return None
        quote = _verify_evidence_substring(raw_evidence[field], complaint_text)
        if quote is not None:
            verified_evidence[field] = quote
            return quote
        if str(raw_evidence[field]).strip():
            review_reasons.append(f"Dropped unverified evidence quote for '{field}' (not an exact substring of the complaint).")
        return None

    # 1. fraud_type
    raw_fraud_type = raw_model_output.get("fraud_type")
    if isinstance(raw_fraud_type, str) and raw_fraud_type.strip() in ALLOWED_FRAUD_CODES:
        fraud_type = raw_fraud_type.strip()
    else:
        fraud_type = "OTHER"
        review_reasons.append(f"Invalid fraud_type '{raw_fraud_type}' replaced with OTHER.")
    ft_evidence = accept_evidence("fraud_type")

    # 2. money_lost (must be strict boolean)
    raw_money_lost = raw_model_output.get("money_lost")
    if isinstance(raw_money_lost, bool):
        money_lost = raw_money_lost
    else:
        money_lost = False
        review_reasons.append(f"Non-boolean money_lost '{raw_money_lost}' treated as false for safety.")
    accept_evidence("money_lost")

    # 3. amount_lost (whole integer >= 0, 0 if no loss, null if lost but unknown)
    raw_amount = raw_model_output.get("amount_lost")
    amount_lost, amount_type_ok = _coerce_amount(raw_amount)
    if not amount_type_ok:
        review_reasons.append(f"Invalid amount_lost value '{raw_amount}' could not be validated cleanly.")
    amt_evidence = accept_evidence("amount_lost")

    if not money_lost:
        if amount_lost not in (0, None):
            review_reasons.append(
                f"Model returned amount_lost={amount_lost} while money_lost=false; reset amount_lost to 0."
            )
        amount_lost = 0
        # Keep evidence clean: do not keep an amount_lost quote when 0 was forced with no loss
        verified_evidence.pop("amount_lost", None)
    else:
        if amount_lost is None:
            review_reasons.append("Money was reported lost, but amount_lost is unknown (null); officer should confirm.")
        elif amount_lost == 0:
            # Inconsistent: money_lost=true cannot mean 0 rupees lost
            amount_lost = None
            review_reasons.append("Model returned money_lost=true with amount_lost=0; set amount_lost to null for review.")
        else:
            # General sanity check: small models sometimes copy a bank account or phone number into amount_lost
            if len(str(amount_lost)) >= 10 and str(amount_lost) in _plain_for_grounding(complaint_text):
                review_reasons.append(
                    f"amount_lost ({amount_lost}) is 10+ digits and may be a phone or account number copied by mistake; verify manually."
                )
            # Cross-check if the evidence snippet is a single simple rupee amount that disagrees
            if amt_evidence:
                single_amt = parse_indian_amount_words(amt_evidence)
                if single_amt is not None and single_amt != amount_lost:
                    review_reasons.append(
                        f"amount_lost ({amount_lost}) does not match evidence phrase '{amt_evidence}' ({single_amt})."
                    )
            if _count_money_mentions(complaint_text) >= 2:
                review_reasons.append(
                    "Multiple money amounts appear in the complaint; verify total loss (do not subtract returned money or count decoys)."
                )
            # Ensure every concrete amount_lost has exact supporting evidence copied from the complaint
            if "amount_lost" not in verified_evidence:
                if "money_lost" in verified_evidence and _find_amount_span_in_text(amount_lost, verified_evidence["money_lost"]):
                    verified_evidence["amount_lost"] = _find_amount_span_in_text(amount_lost, verified_evidence["money_lost"])  # type: ignore[assignment]
                else:
                    found_span = _find_amount_span_in_text(amount_lost, complaint_text)
                    if found_span:
                        verified_evidence["amount_lost"] = found_span
                    else:
                        review_reasons.append(f"No verified complaint quote supporting amount_lost ({amount_lost}).")

    # 4. incident_date (YYYY-MM-DD or null; always resolved from reported_on)
    raw_date = raw_model_output.get("incident_date")
    date_evidence = accept_evidence("incident_date")
    incident_date: str | None = None

    # Parse model's raw date strictly
    model_date_iso: str | None = None
    if isinstance(raw_date, str) and raw_date.strip().lower() not in ("", "null", "none"):
        model_date_iso = parse_date_from_text(raw_date.strip(), reported_date)
        if model_date_iso is None:
            review_reasons.append(f"Invalid incident_date '{raw_date}' from model; cleared to null.")

    # Resolve date from verified evidence phrase when possible
    evidence_date_iso: str | None = None
    if date_evidence:
        if VAGUE_DATE_PATTERN.search(date_evidence) and parse_date_from_text(date_evidence, reported_date) is None:
            evidence_date_iso = None
        else:
            evidence_date_iso = parse_date_from_text(date_evidence, reported_date)

    text_dates = _extract_exact_dates_in_text(complaint_text, reported_date)

    if evidence_date_iso is not None:
        # Trust the deterministic calculation from the exact date phrase in the complaint
        if model_date_iso != evidence_date_iso:
            review_reasons.append(
                f"Corrected incident_date from '{model_date_iso}' to '{evidence_date_iso}' using complaint evidence '{date_evidence}'."
            )
        incident_date = evidence_date_iso
    elif model_date_iso is not None:
        # Check whether the model's date actually corresponds to any exact date in the text
        valid_isos = {iso for iso, _ in text_dates}
        if model_date_iso in valid_isos:
            incident_date = model_date_iso
            # Attach exact supporting date phrase if model omitted it or quoted non-date text
            for iso, phrase in text_dates:
                if iso == model_date_iso:
                    verified_evidence["incident_date"] = phrase
                    break
        elif len(text_dates) == 1:
            # Exactly one unambiguous exact date in the text — fix model arithmetic mistakes (e.g. relative date)
            only_iso, only_phrase = text_dates[0]
            review_reasons.append(
                f"Model date '{model_date_iso}' did not match the only exact date in text ('{only_phrase}' -> {only_iso})."
            )
            incident_date = only_iso
            verified_evidence["incident_date"] = only_phrase
        else:
            incident_date = None
            review_reasons.append(
                f"Model date '{model_date_iso}' could not be grounded in the complaint text; cleared to null."
            )
    else:
        # Model returned null: check if there is exactly one exact date phrase in the text
        if len(text_dates) == 1:
            only_iso, only_phrase = text_dates[0]
            incident_date = only_iso
            verified_evidence["incident_date"] = only_phrase
            review_reasons.append(
                f"Model omitted incident_date; filled '{only_iso}' from exact text '{only_phrase}'."
            )
        elif len(text_dates) > 1:
            review_reasons.append("Multiple dates appear in the complaint and model returned no incident_date.")

    # Flag dates strictly after reported_on for officer review
    if incident_date is not None and reported_date is not None:
        try:
            parsed_inc = dt.date.fromisoformat(incident_date)
            if parsed_inc > reported_date:
                review_reasons.append(
                    f"incident_date ({incident_date}) is after reported_on ({reported_date.isoformat()}); officer must verify."
                )
        except ValueError:
            incident_date = None
            review_reasons.append("incident_date failed ISO format validation; cleared to null.")

    # 5. suspect_phones — MUST appear verbatim (after stripping spaces/+/-) in complaint text
    plain_text = _plain_for_grounding(complaint_text)
    raw_phones = raw_model_output.get("suspect_phones")
    suspect_phones: list[str] = []
    if not isinstance(raw_phones, list):
        if raw_phones is not None:
            review_reasons.append("Model suspect_phones was not a list; cleared.")
        raw_phones = []

    for item in raw_phones:
        normalized = _normalize_phone(str(item))
        if normalized is None:
            rejected_values.append(f"phone:{item}")
            review_reasons.append(f"Rejected invalid or toll-free phone '{item}'.")
            continue
        if normalized not in plain_text or _is_toll_free_in_text(normalized, complaint_text):
            rejected_values.append(f"phone:{item}")
            review_reasons.append(f"Rejected ungrounded/invented phone '{item}' (not found in complaint).")
            continue
        if _appears_in_safe_role(normalized, complaint_text, SELF_OR_SAFE_PHONE_BEFORE):
            rejected_values.append(f"phone:{normalized}")
            review_reasons.append(f"Excluded non-suspect phone '{normalized}' (victim, family, or helpline role).")
            continue
        if normalized not in suspect_phones:
            suspect_phones.append(normalized)

    phone_ev = accept_evidence("suspect_phones")
    if suspect_phones and phone_ev is None:
        first_span = _find_exact_span(suspect_phones[0], complaint_text)
        if first_span:
            verified_evidence["suspect_phones"] = first_span
    elif not suspect_phones:
        verified_evidence.pop("suspect_phones", None)

    # 6. suspect_accounts — MUST appear verbatim (after stripping spaces/+/-) in complaint text
    raw_accounts = raw_model_output.get("suspect_accounts")
    suspect_accounts: list[str] = []
    if not isinstance(raw_accounts, list):
        if raw_accounts is not None:
            review_reasons.append("Model suspect_accounts was not a list; cleared.")
        raw_accounts = []

    for item in raw_accounts:
        acc = str(item).strip()
        if not acc:
            continue
        # Basic sanity check: either a UPI ID (contains @) or a bank account number (>= 6 digits)
        is_upi = "@" in acc and not acc.startswith("@") and not acc.endswith("@")
        is_acct_num = bool(re.fullmatch(r"\d{6,20}", acc))
        if not (is_upi or is_acct_num):
            rejected_values.append(f"account:{acc}")
            review_reasons.append(f"Rejected malformed account identifier '{acc}'.")
            continue
        # Reject if identical to a suspect phone number (models sometimes put a 10-digit phone in accounts)
        if is_acct_num and len(acc) == 10 and acc in suspect_phones:
            rejected_values.append(f"account:{acc}")
            review_reasons.append(f"Removed 10-digit phone '{acc}' from suspect_accounts.")
            continue
        # Strict grounding check matching score.py
        if acc not in plain_text:
            rejected_values.append(f"account:{acc}")
            review_reasons.append(f"Rejected ungrounded/invented account '{acc}' (not found in complaint).")
            continue
        if _appears_in_safe_role(acc, complaint_text, SELF_OR_SAFE_ACCOUNT_BEFORE):
            rejected_values.append(f"account:{acc}")
            review_reasons.append(f"Excluded non-suspect account '{acc}' (victim's own or paid by mistake).")
            continue
        if acc not in suspect_accounts:
            suspect_accounts.append(acc)

    acc_ev = accept_evidence("suspect_accounts")
    if suspect_accounts and acc_ev is None:
        first_span = _find_exact_span(suspect_accounts[0], complaint_text)
        if first_span:
            verified_evidence["suspect_accounts"] = first_span
    elif not suspect_accounts:
        verified_evidence.pop("suspect_accounts", None)

    # 7. Check for missing core evidence or overly vague complaint
    if not ft_evidence and fraud_type != "OTHER":
        review_reasons.append(f"No verified complaint quote supporting fraud_type '{fraud_type}'.")
    if (
        fraud_type == "OTHER"
        and not money_lost
        and incident_date is None
        and not suspect_phones
        and not suspect_accounts
    ):
        review_reasons.append("Complaint has very little detail; officer should collect more information.")

    # Never trust a model-supplied needs_review — Python decides strictly from checks above.
    needs_review = len(review_reasons) > 0

    result = {
        "id": complaint_id,
        "fraud_type": fraud_type,
        "money_lost": money_lost,
        "amount_lost": amount_lost,
        "incident_date": incident_date,
        "suspect_phones": suspect_phones,
        "suspect_accounts": suspect_accounts,
        "needs_review": needs_review,
        "evidence": verified_evidence,
    }
    ordered_result = {field: result[field] for field in OUTPUT_FIELDS}

    return {
        "result": ordered_result,
        "review_reasons": review_reasons,
        "rejected_values": rejected_values,
        "injection_detected": injection_hits,
    }
