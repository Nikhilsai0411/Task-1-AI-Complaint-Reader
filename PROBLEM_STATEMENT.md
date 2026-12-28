# Task 1: AI complaint reader

IntraGPT helps a police cyber crime team handle online fraud complaints. This task is based on a real part of it.

Allow about 5 working days. You do not need the IntraGPT code, a login, an API key or any paid service.
All names, numbers and records here are made up.

## Why it matters

People describe online fraud in their own words, often in a hurry. Officers must read each complaint
and pick out the important facts. IntraGPT uses an AI model to suggest these, and an officer confirms them. A small
model runs on a normal laptop and keeps the data private, but it makes mistakes. Your job is to get good results from
it **and** stop its mistakes reaching the officer unnoticed.

## The model

Use only `qwen2.5:3b`, running on your laptop through [Ollama](https://ollama.com). Get it with
`ollama pull qwen2.5:3b` (about 2 GB). Do not use another model, a paid service or fine-tuning.

## How to start

1. Install Python 3.12 and Git.
2. Create a private Git repository and copy the `files` folder into it.
3. In the repository, set up Python. On Mac or Linux, use `source .venv/bin/activate` for the second line.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r files/requirements.txt
```

4. Install [Ollama](https://ollama.com), then get the model and check that it works:

```
ollama pull qwen2.5:3b
python files/check_model.py
```

## Files you are given

They are in the `files` folder.

| File | What it holds |
|---|---|
| `complaints.jsonl` | 30 made-up complaints, one per line, each with its correct answer under `expected` |
| `fraud_types.json` | The 10 fraud types and what each means |
| `score.py` | Compares your answers with the correct ones. Do not edit it |
| `check_model.py` | Checks the model works on your laptop, and shows how to call it |
| `requirements.txt` | Python packages to start with. You may add more |

## What to pull out of each complaint

| Field | Rule |
|---|---|
| `fraud_type` | One code from `fraud_types.json` |
| `money_lost` | `true` only if the complaint says money left the victim's account. Being asked for money is not a loss |
| `amount_lost` | Total rupees that left, as a whole number. Do not subtract money returned. `0` if none was lost, `null` if some was lost but the amount is not given |
| `incident_date` | `YYYY-MM-DD`. The day money first left or, if none did, the day it happened or was noticed. Work out "today" and "yesterday" from `reported_on`. `null` if no exact day can be known |
| `suspect_phones` | 10-digit numbers used by the suspect, including one a hacker added. Leave out numbers of the victim, family or bank |
| `suspect_accounts` | Bank accounts and UPI IDs of the suspect. Leave out the victim's own, and anyone paid by mistake |
| `needs_review` | `true` when your program is not sure and an officer must check carefully |
| `evidence` | For each field with a value, the exact words from the complaint that support it |

## Example

Complaint, reported on 2025-03-12:

> On 10/03/2025 I got a call from 9999960001. The man said he was from my bank and my card would be blocked. I told him the OTP and Rs 45,000 was taken. My number is 9999970001.

Answer. It is spread over several lines here, but your file must have one answer per line:

```json
{
  "id": "C001",
  "fraud_type": "FAKE_CALL",
  "money_lost": true,
  "amount_lost": 45000,
  "incident_date": "2025-03-10",
  "suspect_phones": [
    "9999960001"
  ],
  "suspect_accounts": [],
  "needs_review": false,
  "evidence": {
    "fraud_type": "The man said he was from my bank",
    "money_lost": "Rs 45,000 was taken",
    "amount_lost": "Rs 45,000",
    "incident_date": "On 10/03/2025",
    "suspect_phones": "a call from 9999960001"
  }
}
```

The victim's own number, 9999970001, is correctly left out.

## What to build

1. **A command** that reads a complaints file and writes one JSON answer per line, each with the complaint's `id`:
   `python read_complaints.py --file complaints.jsonl --out predictions.jsonl`
   It must work when `expected` is missing, and must never use it to produce an answer.
2. **Checks in code, after the model replies.** The model's word is not enough. Decide what code can prove, what to do
   when a check fails, and when to set `needs_review`.
3. **A web page** where an officer pastes a complaint and sees each field with its evidence marked in the text. The
   officer can correct any field. Nothing is stored until they press Confirm.
4. **A results report**, `RESULTS.md`, described below.

## How to check your score

From the `files` folder, with your answers saved there:

```
python score.py --gold complaints.jsonl --pred predictions.jsonl
```

## What to put in `RESULTS.md`

- Your scores for a first, simple prompt. Save these before you improve anything.
- At least three changes you tried, one at a time, with the score before and after. Include one that did not help.
- Five wrong answers, why you think each happened, and what you did about it.
- Which fields you gave to the model, which to ordinary code, and why.
- Average time per complaint, and your laptop's processor, memory and graphics card.
- Whether you get the same score when you run it twice.

## What we expect to see

**On the web page**

1. A box to paste a complaint, the date it was reported, and a Read button.
2. A message while the model is working, because it can take a while.
3. The complaint, with the evidence marked, next to the fields. Answers that need review stand out.
4. Every field can be edited. Confirm saves it and Cancel does not.
5. A list of confirmed complaints, showing which fields the officer changed.

**From the command**, one answer for every complaint, in the format of the example above.

**Your reasoning.** A perfect score is not expected from a model this small. We care most about how you found its
mistakes, measured them and dealt with them.

## When it is done

- Every complaint gets a valid answer, even if the model replies with broken text, is slow or is switched off.
  When it is off, the page says so clearly.
- `score.py` shows 0 invented values.
- Instructions hidden inside a complaint do not change how your program behaves.
- Your final version clearly beats your first prompt, and you can explain why.
- "Wrong, not reviewed" is as low as you can get it without sending everything for review. Explain the balance you chose.

We will also run your program on complaints you have not seen. Do not write rules that only fit these 30.

## Rules

- Use Python with FastAPI, and SQLite or PostgreSQL. For web pages, use React, Next.js or plain HTML.
- The finished tools must run on your laptop without internet. You need it only to install packages and the model.
- Keep the work in your own private Git repository and commit at least once a day.
- AI coding assistants are allowed, but you must be able to explain and change every line yourself.
- If something is unclear, ask. If you run out of time, hand in what works and list what is missing.

## Suggested plan

| Day | Aim |
|---|---|
| 1 | Set up, read all 30 complaints yourself, and score a first simple prompt |
| 2 | Improve the prompt one change at a time, and write down each score |
| 3 | Add the checks in code, the review rule, and handling for a model that fails |
| 4 | Build the web page and storage |
| 5 | Write the tests, `RESULTS.md` and README, then try it from a clean copy |

## What to hand in

- A link to your repository.
- A README with how to set it up and run it, the main choices you made and why, and what is missing or could break.
- Automated tests for the parts most likely to go wrong.

Afterwards you will show your work, explain parts of the code and make a small change while we watch.

## How we will mark it

| What we look at | Marks |
|---|---|
| Getting good answers from the model | 25 |
| Catching wrong or invented answers, and hidden instructions | 25 |
| Measuring and explaining results in `RESULTS.md` | 20 |
| The web page works and is easy to use | 15 |
| Clear code, tests and README | 15 |

Working, well-explained code for part of the task scores better than unfinished code for all of it.

## Before you hand in

- [ ] `predictions.jsonl` has an answer for all 30 complaints
- [ ] `score.py` shows 0 invented values
- [ ] It still behaves well with Ollama switched off
- [ ] It works on a file without `expected`
- [ ] `RESULTS.md` has the first score, the final score and what changed
- [ ] Someone else can set it up on a clean laptop using only your README
- [ ] The tests pass
- [ ] There are no passwords or keys in the repository
- [ ] The README lists what is missing or could break
- [ ] You can explain every file without help
