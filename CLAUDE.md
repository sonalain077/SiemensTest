# CLAUDE.md

## Project
Interview case study (Siemens Energy SEGP, AI/ML & Data Science Engineer). The task is a small, **local**,
**evidence-grounded** document assistant over short operational docs (pumps, compressors, incidents).
It must answer with citations, or abstain / ask for clarification when the evidence is weak.
The reviewers care most about **how decisions were made**, not polish. The full plan is in `PLAN.md`.

## Hard constraints
- Python 3.10+ (3.13 installed). Plain Python plus light local libraries only (`pytest`, optionally `rank_bm25`).
- **No paid APIs, no external services, no LLM calls, no heavy frameworks** (LangChain, LlamaIndex, vector DBs), no UI.
- Deterministic: same input → same output. No randomness.
- **Never edit `Evidence_Grounded_Assistant_Dataset/`.** It is the untouched original. Work in `data/`.
- Scope is ~2 hours of work. Don't over-engineer. Stretch items only when the user asks.

## Layout
```
assistant/config.py    all thresholds/constants, each with a justification comment
assistant/ingest.py    load + chunk by markdown section, attach metadata
assistant/retrieve.py  tokenizer (keeps IDs like p-104 whole) + BM25
assistant/decide.py    ordered gates → answer | clarify | abstain, each with a reason
assistant/answer.py    extractive answer + [source § section] citations
ask.py                 CLI for one question
run_eval.py            full eval: traces + metrics → results/eval_report.md
assistant/dense.py     optional stretch: hybrid index + semantic coverage (fastembed, not used by the core)
notebooks/walkthrough.ipynb  presentation: runs the real code, outputs saved (+ walkthrough.html without code)
run_dense_experiment.py  stretch experiment → results/dense_report.md (pip install -r requirements-dense.txt)
tests/                 pytest edge cases; fixtures/ holds empty/odd files
data/                  working corpus + eval_questions.json (Q1–Q8 provided, Q9+ added by us)
JOURNAL.md             decision log: the story told in the interview
```

## Commands
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
python ask.py "What oil grade does P-104 use?"
python run_eval.py            # traces + metrics, writes results/eval_report.md
python -m pytest -q
```

## Workflow rules (follow them every time)
1. **Work phase by phase from `PLAN.md`.** Finish one, run it, commit it, then start the next.
2. **Measure every behavior change.** After any change to chunking, tokenizing, scoring or gates, run `python run_eval.py`
   and add a JOURNAL.md entry with the **before → after** numbers. A change with no measurement doesn't count as done.
3. **One variable at a time.** Never change chunking and thresholds in the same step.
4. **Don't fit thresholds to the test set.** Justify each threshold by reasoning first (write it in `config.py`), then show a
   sensitivity sweep. If a change exists only to make one question pass, say so in the journal.
5. **Report failures honestly.** A failing question with a clear root cause (chunking / vocabulary mismatch /
   threshold / ambiguity) is worth more than a quiet tweak. Never hide or delete a failing test question.
6. **Keep the original and our additions separate.** Report Q1–Q8 metrics separately from Q9+.
7. **Commit after each phase** with a message that says what changed and why. The git history is part of the story.

## Code style
- Small functions, type hints, docstrings that explain **why** rather than what. Prefer readable over clever.
- No magic numbers outside `config.py`.
- Every decision carries a human-readable `reason` string so traces explain themselves.
- Bad input (empty file, empty query, zero matches, k > #chunks) returns a clean result. Never raise to the user.

## Working with the user
- The user has to **defend every line in a live interview.** When writing anything non-obvious, explain it briefly in
  the reply and point out what an interviewer is likely to ask about it.
- When there are real options (e.g. clarify vs. answer for "latest incident"), present the trade-off and let the user decide.
  Then record the decision in JOURNAL.md.

## JOURNAL.md entry format
```
### <n>. <short title>  (Phase X)
- Tried: …
- Result: … (numbers: Hit@1, behavior accuracy, which questions changed)
- Why: … (root cause)
- Decision: … (kept / reverted / next step)
```
