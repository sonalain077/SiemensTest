# Plan — Evidence-Grounded Document Assistant

> Siemens Energy SEGP · AI/ML & Data Science Engineer — Case Study
> Goal: a small, local, explainable assistant that **answers only when the documents back it up**,
> cites its sources, and **abstains or asks for clarification** otherwise.

---

## 1. Guiding principle

In operations, **a wrong answer costs more than no answer.** Every design choice below leans the
same way: prefer abstaining over guessing, prefer quoting the text over writing new text, and prefer
rules you can explain over tuning that hides what is going on.

The method is the same throughout: **set up a baseline → measure → change one thing → measure again → write it down.**

---

## 2. Dataset decision: keep the provided set, then add to it with a purpose

| Option | Verdict | Why |
|---|---|---|
| Replace with public docs (real manuals) | ✗ | Real manuals are long PDFs, but the brief asks for *short* docs. Setting them up eats the 2h budget and teaches nothing new. Reviewers also can't check the answers easily. |
| Use the provided set only | ~ | Clean and comparable, but tiny (4 docs, ~10 sections). Almost any retriever gets Hit@1 ≈ 100%, so it doesn't test much. |
| **Keep the provided set + add targeted additions** | ✓ | Official results stay directly comparable. Each addition targets **one named failure mode**, which shows deliberate test design. |

**Additions (each one tests something specific):**

| Addition | Failure mode it tests |
|---|---|
| `pump_p105_maintenance.md`, a sister pump with *different* limits (5th doc, inside the 3–5 limit) | Mixing up similar equipment, and real ambiguity ("the pump") |
| Q9 paraphrase: *"How often should the P-104 seal be changed?"* (doc says "Replace … every 18 months") | Vocabulary mismatch |
| Q10 near-miss: *"What is the bearing temperature trip limit for C-202?"* (only P-104 has one) | Wrong-source answer: the pump doc ranks highly but is about the wrong equipment |
| Q11 ambiguous: *"What is the pump's alarm threshold?"* (P-104 vs P-105) | Ambiguity between similar entities |
| Q12 answerable across sections: *"What caused the P-104 trip and what was done to fix it?"* (Root Cause + Corrective Actions sections) | Answers that need more than one chunk |
| Q13 control for Q12: *"What corrective actions followed the P-104 trip, and what oil was used?"* (one section only) | Control: if Q13 passes and Q12 fails, the problem is multi-chunk answers |
| Edge-case fixtures (empty file, whitespace-only, no headings) in `tests/fixtures/` | Robustness. **These are kept out of the main corpus.** |

**Rules:** the original folder `Evidence_Grounded_Assistant_Dataset/` is never edited. Results are reported
**separately** for Q1–Q8 (official) and Q9–Q13 (mine), so my additions can't inflate the official numbers.

---

## 3. Architecture (one line per stage)

```
docs ──► ingest & chunk ──► BM25 index ──► retrieve top-k ──► decision gates ──► answer | clarify | abstain
                (metadata)                    (scores)          (explicit rules)      (+ citations)
```

### Repo layout
```
CLAUDE.md                 instructions for the AI assistant
PLAN.md                   this file
JOURNAL.md                decision log: what I tried, what broke, why (the "how I did it")
README.md                 setup, how to run, results table, assumptions, limitations
requirements.txt
data/docs/                working copy of the corpus (4 provided + 1 added)
data/eval_questions.json  Q1–Q8 provided + Q9–Q13 added
assistant/
  config.py               EVERY threshold/constant, each with a one-line justification
  ingest.py               load files, chunk by markdown section, attach metadata
  retrieve.py             tokenizer + BM25 (pure Python, ~40 lines)
  decide.py               gates: unknown entity → weak evidence → entity filter → ambiguity → answer
  answer.py               extractive answer + citation formatting
ask.py                    CLI: python ask.py "question"
run_eval.py               runs the test set, prints traces, writes results/eval_report.md
tests/test_edge_cases.py  pytest robustness tests
```

---

## 4. Phases

### Phase 0 — Setup (≈10 min)
- `git init` and commit after **every** phase, so the commit history tells the story too.
- Copy the provided docs and questions into `data/`. Add the extra doc and questions (Section 2).
- Create a venv and `requirements.txt` (aim for: `pytest`, and optionally `rank_bm25` for a cross-check).
- **Done when:** `data/` is ready, the first commit is made and JOURNAL entry 0 is written.

### Phase 1 — Ingest & chunk (≈20 min)
- Load `.md`/`.txt`. **Skip** empty or whitespace-only files with a warning instead of crashing.
- Chunk = one `##` section. Metadata: `chunk_id, source, doc_title (H1), section (H2), text`.
- **Contextual header:** index `doc_title + section + body`.
  *Why:* the body of the "Root Cause" section of INC-2026-041 never says "P-104". Without the title it can't be found by equipment.
- Fallback for files without headings: split into paragraph chunks.
- **Done when:** `python -m assistant.ingest` prints the chunk table (≈12 chunks) with metadata.

### Phase 2 — Retrieve (≈20 min)
- **Tokenizer:** lowercase, a small stopword list, and **equipment/incident IDs kept as one token**
  (`p-104`, `c-202`, `inc-2026-041`). *Why:* a naive split turns "P-104" into `p` + `104`, and `104` matches noise.
- **BM25** (k1=1.5, b=0.75), hand-written so every score can be explained.
  - *Why BM25 rather than TF-IDF:* repeated terms count less and less (term-frequency saturation), and long chunks don't win just for being long (length normalization). It is the standard lexical baseline.
  - *Why not embeddings first:* exact IDs and numbers (P-104, 92 C) matter most here, and lexical matching handles them reliably. Embeddings are a stretch experiment (Phase 7).
- **Done when:** `retrieve("oil grade P-104")` returns ranked chunks with scores.

### Phase 3 — Decide: answer / clarify / abstain (≈30 min) ← the core of the case
> This is the plan as first written. What was built differs: gate 4 (`MIN_SCORE`) was dropped in favour of IDF-weighted coverage (JOURNAL entries 4 and 6), and gate 2b was added (entry 9).

Gates applied **in order**. Each one returns a `reason` string, so every decision can be traced.

| # | Gate | Rule | Targets |
|---|---|---|---|
| 1 | Empty query | No content terms left after stopword removal → abstain | edge cases |
| 2 | Unknown entity | Query names an ID (`P-104`, `INC-2026-119`) that appears in no doc → abstain | Q6 |
| 3 | Entity filter | Query names a known ID → keep only chunks about that entity | Q10 (wrong-source) |
| 4 | Weak evidence | top BM25 score < `MIN_SCORE` **or** query-term coverage of top chunk < `MIN_COVERAGE` → abstain | Q4, Q5 |
| 5 | Ambiguity | Query names no entity **and** top candidates within `AMBIGUITY_MARGIN` come from different entities → clarify, listing each option with its citation | Q7, Q8, Q11 |
| 6 | Answer | Extractive: return the best-matching bullets/sentences **word for word** from the top chunk (plus the 2nd chunk if same entity and it also passes coverage) with `[source § section]` | Q1–Q3, Q9, Q12 |

- **Why coverage and not just a score threshold:** raw BM25 has no fixed scale (it shifts with corpus size and query length).
  "What fraction of the question's content words does the evidence contain?" is easy to explain and catches
  near-misses like Q5, where the topic (anti-surge valve) is present but the fact asked for (vendor part number) isn't.
- **Why extractive rather than generated:** nothing is written that isn't in the documents, so procedures can't be invented.
  Trade-off: less fluent answers, and no direct yes/no (Q3 returns the bullet that says "no V-belts").
- **Thresholds:** first set them by reasoning and write the reason in `config.py`. Then run a **sensitivity sweep**.
  Be explicit that 12 questions are too few to calibrate thresholds without overfitting.
- **Done when:** `python ask.py "<question>"` prints decision, answer/clarification, citations, reason.

### Phase 4 — Evaluate (≈20 min)
`run_eval.py` prints, for **every** question:
`id · type · question · expected behavior & sources · top-3 chunks with scores & coverage · decision + reason · answer · PASS/FAIL`

Metrics (official Q1–Q8 and extended Q9–Q13 reported separately):
- **Hit@1, Hit@3** on answerable questions (hit = an expected source appears in the top-k). This is the metric the brief requires.
- **Behavior accuracy** per type (answer / abstain / clarify).
- **Abstention precision/recall**: did it abstain when it should, and only then?
- **Chunking comparison:** run the same eval with `whole-doc` vs `section` vs `bullet` chunks (one config flag) → one small table.

Results are written to `results/eval_report.md`.

### Phase 5 — Miss analysis (≈10 min)
For every failure, label the root cause with the brief's categories:
**chunking · ranking/vocabulary mismatch · threshold cutoff · ambiguity.**
Write at least one full deep dive in JOURNAL.md (trace, root cause, fix tried, before/after).

Hypotheses to **check, not assume**:
- Q2: date format mismatch ("March 14, 2026" in the question vs "2026-03-14" in the doc), and the root cause sits in a different chunk from the date.
- Q1: the answer spans two sections (oil grade vs temperature limits), so a single-chunk answer is incomplete.
- Q5: a near-miss that a pure score threshold probably lets through.
- Q8: "latest" can arguably be settled by date (July > March). Decide whether to clarify or answer, and defend it.

### Phase 6 — Edge cases & tests (≈10 min)
pytest: empty file · whitespace-only file · file without headings · empty corpus folder · empty query ·
stopword-only query · nonsense query (`"xyzzy"`) · `k` larger than chunk count. **All must return cleanly, never crash.**

### Phase 7 — Write-up (≈20 min)
- **README.md:** setup (3 commands), how to run, results table, assumptions, limitations, next steps.
- **JOURNAL.md:** tidy it up, but don't rewrite history.
- **Walkthrough outline** (5 min): problem framing → data decision → baseline → what broke → fixes with numbers → limitations.

### Stretch (only if time is left, clearly marked optional)
- Local embeddings (`all-MiniLM-L6-v2`) vs BM25 on the vocabulary-mismatch question. Needs a one-time ~80 MB model download.
- Hybrid BM25 + embeddings score.

---

## 5. Definition of done (mapped to the brief)

- [x] 3–5 short docs + ~8+ questions covering answerable / unanswerable / ambiguous  *(§2)*
- [x] Chunking keeps source + section metadata  *(Phase 1)*
- [x] Explainable retrieval (BM25)  *(Phase 2)*
- [x] Concise answers with citations, or explicit abstention  *(Phase 3)*
- [x] Empty files / zero-match queries don't crash  *(Phase 6)*
- [x] Per-question trace: question, expected, top chunks + scores, output  *(Phase 4)*
- [x] At least one miss inspected, with its root cause labelled  *(Phase 5)*
- [x] Hit@k reported for answerable questions  *(Phase 4)*
- [x] README with setup, results table, assumptions, limitations  *(Phase 7)*
- [x] Runs locally, no paid APIs, Python 3.10+, light dependencies  *(tested on 3.13 only)*
