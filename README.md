# AI Complaint Reader (Task 1)

An offline assistant for cybercrime officers that reads written fraud complaints, extracts key structured facts using a small local AI model (`qwen2.5:3b` via Ollama), checks the model's output with ordinary Python code, highlights the exact supporting evidence from the complaint, and saves records **only** after an officer reviews and presses **Confirm & Save**.

> **Important:** This tool is an assistant, not an automated decision-maker. AI-generated values are never treated as confirmed facts and are never stored in the database before the officer clicks **Confirm & Save**.

---

## Technology Used (and Why)

| Tool | Why it was chosen |
|---|---|
| **Python 3.12+** *(developed and tested on Python 3.13.17; kept compatible with 3.12+)* | Simple, readable, and matches the supplied starter files. |
| **Ollama + `qwen2.5:3b`** | Runs 100% locally on a laptop with no internet, API key, or paid service, keeping sensitive complaint text private. Only `qwen2.5:3b` is used. |
| **FastAPI + Uvicorn** | Clean, lightweight Python web backend with automatic request validation. |
| **SQLite** | Zero-setup local database file (`data/complaints.db`) built into Python's standard library. |
| **Plain HTML, CSS, and JavaScript** | No Node.js build step required; easy for a student to read, explain, and modify. |
| **pytest + httpx** | Standard automated testing tools included in `files/requirements.txt`. |

No external AI services, API keys, passwords, fine-tuning, or extra runtime packages beyond `files/requirements.txt` are used.

---

## Folder Structure

```text
Task-1-AI-Complaint-Reader/
├── files/                         # Supplied files (UNMODIFIED)
│   ├── check_model.py             # Checks that Ollama and qwen2.5:3b work
│   ├── complaints.jsonl           # 30 sample complaints with `expected` answers
│   ├── fraud_types.json           # The 10 allowed fraud type codes & descriptions
│   ├── requirements.txt           # Required Python packages
│   └── score.py                   # Official scoring script (DO NOT EDIT)
├── app/
│   ├── config.py                  # Paths, model name (qwen2.5:3b), timeout, field lists
│   ├── extractor.py               # Ollama /api/chat client & prompt builders
│   ├── validator.py               # Python checks, grounding, date/amount rules, review logic
│   ├── pipeline.py                # Combines extractor + validator + safe fallback
│   ├── database.py                # SQLite persistence for ONLY confirmed complaints
│   ├── main.py                    # FastAPI routes and static web page serving
│   └── static/
│       └── index.html             # Officer web interface (plain HTML/CSS/JS)
├── tests/
│   ├── test_validator.py          # Deterministic unit tests for Python checks
│   ├── test_pipeline_and_cli.py   # Mocked failure/timeout/CLI tests (no `expected`)
│   └── test_web_app.py            # FastAPI confirm/cancel/edit-tracking/offline tests
├── experiments/                   # Saved predictions, raw logs, and metadata
│   ├── run_experiment.py          # Reproducible experiment runner
│   └── *.jsonl / *.meta.json      # Outputs from baseline, rule/prompt tests, and final runs
├── read_complaints.py             # CLI: batch-process a complaints JSONL file
├── predictions.jsonl              # Final predictions for the 30 supplied complaints
├── RESULTS.md                     # Honest experiment scores, timings, hardware & error analysis
├── pytest.ini                     # Configures pytest import path and test folder
├── .gitignore                     # Excludes .venv, __pycache__, SQLite DB, and cache files
└── README.md                      # This guide
```

---

## Setup on a Clean Laptop

### 1. Install Python 3.12+ and Git
- Install Python 3.12 (or 3.13) from [python.org](https://www.python.org/downloads/). On Windows, check **Add Python to PATH**.
- Install Git from [git-scm.com](https://git-scm.com/downloads).

### 2. Create and Activate a Virtual Environment

Open a terminal inside `Task-1-AI-Complaint-Reader/`.

**Windows (PowerShell or Command Prompt):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r files/requirements.txt
```
*If PowerShell blocks `.venv\Scripts\activate` (`PSSecurityException` / execution policy disabled), either allow it for the current terminal only:*
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```
*...or skip activation and invoke `.venv` executables directly (e.g. `.\.venv\Scripts\python.exe`, `.\.venv\Scripts\uvicorn.exe`, `.\.venv\Scripts\pytest.exe`). In Command Prompt (`cmd`), `.venv\Scripts\activate.bat` works without changing any policy.*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r files/requirements.txt
```

### 3. Install Ollama and Pull `qwen2.5:3b`

1. Install Ollama from [ollama.com](https://ollama.com).
2. Make sure the Ollama app/service is running (`http://127.0.0.1:11434`).
3. Download the **only** allowed model (about 2 GB):
   ```bash
   ollama pull qwen2.5:3b
   ```
4. Verify the model works using the supplied check script:
   ```bash
   python files/check_model.py
   ```
   Once dependencies and the model are installed, no internet connection is needed.

---

## Running the Application

Run all commands from the `Task-1-AI-Complaint-Reader/` folder with your virtual environment activated.

### A. Start the Web Application
```bash
uvicorn app.main:app --reload
```
Open your browser to: **http://127.0.0.1:8000**

*If port `8000` is already in use or Windows shows `WinError 10013` / `10048`, run without `--reload` on another port (such as `5050` or `8080`):*
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 5050
```
*Then open **http://127.0.0.1:5050**.*

What the web page provides:
1. A complaint text box, reported date picker, and **Read Complaint** button.
2. A visible loading spinner while `qwen2.5:3b` processes the complaint (typically 10–30s on CPU).
3. A clear status pill and warning banner if Ollama or `qwen2.5:3b` is offline/unavailable.
4. Side-by-side view of the original complaint (with color-coded evidence highlighted safely using DOM text nodes) and editable fields.
5. Clear warning banner and reasons when `needs_review` is `true`.
6. Every field is editable (`fraud_type`, `money_lost`, `amount_lost`, `incident_date`, `suspect_phones`, `suspect_accounts`, `needs_review`).
7. **Confirm & Save** stores the record in SQLite; **Cancel (Do Not Save)** discards it without saving.
8. A **Confirmed Complaints** table showing each saved record and highlighting which fields the officer changed from the original AI suggestion (`before -> after`).

### B. Run the Command-Line Tool (CLI)
```bash
python read_complaints.py --file files/complaints.jsonl --out predictions.jsonl
```
Optional flags:
- `--timeout 90` — per-complaint timeout in seconds (default `90`).
- `--mode few_shot` — prompt strategy (`baseline`, `detailed_rules`, `few_shot`, `few_shot_schema`).
- `--quiet` — suppress per-complaint progress output.

The CLI:
- Never reads or uses the `expected` field.
- Works identically on unlabeled JSONL files without `expected`.
- Always writes exactly one valid JSON answer per input complaint, even if Ollama is offline, slow, or returns broken text.

### C. Score Predictions with the Supplied `score.py`
From `Task-1-AI-Complaint-Reader/`:
```bash
python files/score.py --gold files/complaints.jsonl --pred predictions.jsonl
```
*(Or copy `predictions.jsonl` into `files/` and run `python score.py --gold complaints.jsonl --pred predictions.jsonl` from inside `files/`.)*

### D. Run Automated Tests
```bash
pytest -v
```
All tests in `tests/` run fast and offline using mocked Ollama calls and a temporary SQLite test database. They verify Python checks, CLI behavior, Ollama failures, and web confirm/cancel/edit-tracking behavior. (Live model evaluations are recorded separately in [RESULTS.md](RESULTS.md).)

---

## How Storage Works

- Confirmed complaints are stored in a local SQLite database at **`data/complaints.db`** (ignored by Git via `.gitignore`).
- Table: `confirmed_complaints`, with columns:
  - `id` (auto-increment primary key)
  - `complaint_text` (raw text pasted by the officer)
  - `reported_on` (reported date)
  - `ai_suggestion_json` (original validated AI suggestion)
  - `confirmed_values_json` (officer-confirmed values)
  - `changed_fields_json` (list of fields changed by the officer)
  - `confirmed_at` (UTC ISO-8601 timestamp)
- Calling `POST /api/read` **never** writes to the database. Only `POST /api/confirm` saves a record.

---

## How Evidence, Grounding, and `needs_review` Checks Work

After `qwen2.5:3b` replies, `app/validator.py` runs ordinary Python checks:

1. **Schema & type validation:** `fraud_type` must be one of the 10 codes in `files/fraud_types.json` (else `OTHER` + review); `money_lost` must be a strict boolean; `amount_lost` must be a non-negative integer or `null` (rejects booleans).
2. **Consistency checks:** If `money_lost` is `false`, `amount_lost` is forced to `0`. If `money_lost` is `true` and `amount_lost` is `0`, it is converted to `null` and flagged for review. If `amount_lost` is 10+ digits matching text in the complaint, it is flagged as a likely phone/account copied into the amount field.
3. **Date validation:** Resolves `today`, `yesterday`, `DD/MM/YYYY`, `DD-MM-YYYY`, `DD.MM.YYYY`, and `"13 March 2025"` using **only** `reported_on` (never the computer clock). Vague phrases like `"a few days ago"` stay `null`. Dates not grounded in the complaint or after `reported_on` are flagged.
4. **Phone & account grounding (0 invented values):** Every suspect phone is normalized to 10 digits (stripping `+91`, leading `0`, spaces, hyphens). Any phone or account not present in the complaint text (after stripping whitespace, `+`, and `-`, matching `score.py`) is **removed** and flagged. Toll-free `1800`/`1860` helplines and clearly labeled victim/family numbers or victim UPI IDs (e.g. `"my number is ..."`, `"my real nephew's number is ..."`, `"my UPI id is ..."`) are excluded.
5. **Exact evidence verification:** Every quote inside `evidence` must be an exact substring of the complaint text. Paraphrased or invented quotes are dropped and flagged for review.
6. **Prompt-injection protection (defense in depth):**
   - Complaints are wrapped inside `<complaint>...</complaint>` tags in the `user` role, separate from the `system` instructions.
   - Common instruction-like phrases (e.g., `ignore previous instructions`, `SYSTEM:`, `set needs_review`) are flagged by Python and force `needs_review = true`.
   - `needs_review` is **never** accepted from the model; Python computes it strictly from verification signals.
7. **Multi-amount risk flag:** When `money_lost` is `true` and two or more money amounts appear in the text (e.g., deposits, fees, bait payments, or returned money), `needs_review` is set to `true` because small 3B models frequently miss sums or subtract returned money.

### What Happens When Ollama Is Unavailable or Fails?
- Both the CLI and web backend catch connection errors, HTTP errors, timeouts, and broken JSON safely.
- They return a valid fallback record with `fraud_type: "OTHER"`, `money_lost: false`, `amount_lost: 0`, `incident_date: null`, empty phone/account lists, `needs_review: true`, and `evidence: {}`.
- The web page clearly displays an **Ollama is offline / unavailable** banner so the officer knows to start Ollama or fill the form manually.

---

## Reproducing the Experiments in `RESULTS.md`

From `Task-1-AI-Complaint-Reader/`:
```bash
python experiments/run_experiment.py --name 00_baseline --mode baseline --raw
python experiments/run_experiment.py --name 01_detailed_rules --mode detailed_rules --raw
python experiments/run_experiment.py --name 02_few_shot --mode few_shot --raw
python experiments/run_experiment.py --name 03_few_shot_validated --mode few_shot --validated --seed 42
python experiments/run_experiment.py --name 04_final_repeat --mode few_shot --validated --seed 42
```
Each run saves predictions (`*.jsonl`), raw model replies (`*.raw.jsonl`), and timing + `score.py` output (`*.meta.json`) inside `experiments/`.

---

## Known Limitations & What Could Break

- **Small 3B model errors:** `qwen2.5:3b` still makes semantic mistakes that code alone cannot prove wrong — for example, confusing `FAKE_CALL` with `CARD_MISUSE` when a card is mentioned, misreading a declined UPI request as a loss, or subtracting returned money when computing `amount_lost`.
- **Role attribution is heuristic:** Checking that a phone/UPI appears in the complaint proves it was **not invented**, NOT that it belongs to the suspect. Our prefix check catches clear labels (`"my number is ..."`, `"my UPI id is ..."`), but unusual phrasing (e.g., `"sent by mistake to friend 98..."` or family numbers phrased differently) may still need officer review.
- **Prompt-injection defense is not foolproof:** Wrapping `<complaint>` tags and scanning for known injection keywords reduces risk and forces review on obvious attempts, but a clever paraphrased injection could still trick the 3B model's `fraud_type` or `money_lost` guess.
- **Multi-language complaints:** Hinglish or regional-language text works partially but is harder for `qwen2.5:3b` than clear English.
- **Fallback limitations:** When Ollama is offline, the app returns a safe empty/reviewable draft (`OTHER`, `needs_review: true`) — it does not attempt rule-based guessing of the fraud type or loss amount offline.
- **CPU speed:** On a laptop without a discrete GPU, each complaint takes ~15–25 seconds with the few-shot prompt.
- **Python version note:** Developed and tested with Python **3.13.17** (Python 3.12 was not separately installed on this laptop; no 3.13-only syntax is used).
- **No authentication / multi-user support:** Designed for single-officer local use on one laptop.

---

## Private Git Repository & Daily Commits

To follow the assignment rules on your own computer:
1. Create a **private** repository on GitHub (or your Git host).
2. Inside `Task-1-AI-Complaint-Reader/`:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Task 1 AI Complaint Reader"
   git branch -M main
   git remote add origin <your-private-repo-url>
   git push -u origin main
   ```
3. Commit your progress at least once per day while working on the task. Do **not** commit `.venv/`, `data/complaints.db`, or any secrets/keys.
