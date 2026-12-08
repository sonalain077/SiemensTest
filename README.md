# Evidence-Grounded Document Assistant

A small local assistant that answers questions about short operational documents (pumps, a compressor, incident reports).
For each question it either answers with a citation, asks which equipment you mean, or says it can't answer from the documents.
Every decision comes with a one-line reason.

It runs offline in plain Python. No LLM, no paid API, no framework, and the same question always gets the same output.

```text
$ python ask.py "What is the P-105 alarm threshold?"
ANSWER (Evidence holds 100% of the question's content.)
  - Bearing housing temperature: typically 55 C to 70 C; alarm threshold is 85 C, trip threshold is 95 C.  [pump_p105_maintenance.md § Normal Operating Envelope]

$ python ask.py "What is the pump's alarm threshold?"
CLARIFY: The question fits 2 different pieces of equipment about equally well.
  Which one do you mean?
  - P-105: Booster Pump P-105 — Operating & Maintenance Notes  [pump_p105_maintenance.md § Normal Operating Envelope]
  - P-104: Centrifugal Feed Pump P-104 — Operating & Maintenance Notes  [pump_p104_maintenance.md § Normal Operating Envelope]

$ python ask.py "What was the final post-mortem root cause report for incident INC-2026-119?"
ABSTAIN: I can't answer this from the documents.
  Reason: No document mentions INC-2026-119.
```

The quickest overview is [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb), which GitHub shows with all its
outputs. `notebooks/walkthrough.html` is the same without the code, to open in a browser after downloading.

## Setup

Python 3.10 or newer. I developed and tested it on 3.13 only. The core needs nothing but `pytest`.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt    # Windows
# python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt   # macOS / Linux

python ask.py "What oil does P-104 use?"      # one question
python ask.py --all                           # all eval questions, one line each
python run_eval.py                            # full traces and metrics, written to results/eval_report.md
python -m pytest -q                           # 82 tests, plus 6 for the optional experiments
```

The semantic-search experiments are optional: `pip install -r requirements-dense.txt`, then `python run_dense_experiment.py`
(downloads two small models, about 150 MB, the first time). `requirements-notebook.txt` is only needed to re-run the notebook.

## How it works

```
question -> tokenize -> BM25 over section chunks -> decision rules -> answer / clarify / abstain
```

**Chunks.** One chunk per markdown section, so 13 chunks for the 5 documents. Each chunk keeps its file, section and the equipment ID
from the document title. I index the title together with the section, but only quote the section text. Without the title, the
incident's root-cause section can't be found for "what caused the P-104 trip?", because it never mentions P-104.

**Retrieval.** BM25 with the usual defaults (k1 = 1.5, b = 0.75). I wrote it myself (about 40 lines) and test it against a score
computed by hand. The tokenizer keeps IDs like `P-104` as one token and does light stemming. I went with keyword search because the
exact tokens matter most here (P-104 vs P-105, 80 C vs 85 C) and because you can see which words matched. I did try embeddings,
see Experiments.

**Decision rules**, checked in this order (`assistant/decide.py`, thresholds in `assistant/config.py`):

| # | Rule | Result |
|---|---|---|
| 1 | No content words left in the question | abstain |
| 2 | The question names an ID that no document mentions | abstain |
| 2b | It names more than one piece of equipment | clarify, ask for one at a time |
| 3 | It names a known ID | keep only chunks about that equipment |
| 4 | Evidence = top chunk + chunks of the same document scoring at least half as much | |
| 5 | Coverage below 0.50 | abstain |
| 6 | No ID named, and another piece of equipment scores at least 80% of the top | clarify |
| 7 | Otherwise | answer, quoting the lines with their source |

Coverage is the share of the question's words found in the evidence, weighted by how rare each word is (IDF). A word that appears in
no document gets the highest weight. That's on purpose: I'd rather decline than answer wrong.

I use coverage instead of a minimum BM25 score because a high score only says a passage matches the topic, not that it answers the
question. Q5 (asks for a vendor part number that isn't in the documents) scores higher than five of the six answerable questions.
A score cutoff strict enough to block every wrong answer keeps 1 of the 6 answerable questions; coverage keeps 4 (§3.3 of the report).

## Data

The provided documents and questions Q1–Q8 are untouched in `Evidence_Grounded_Assistant_Dataset/`, and I report them separately.
In `data/` I added one document and six questions, each aimed at a specific weakness:

- `pump_p105_maintenance.md`: same layout as P-104 but different numbers and grease instead of oil, to see if the two pumps get mixed up.
- Q9 synonyms, Q10 a near-miss on the wrong equipment, Q11 an ambiguous "the pump", Q12 an answer that needs two sections,
  Q13 the single-section version of Q12 as a control, Q14 a question about two pumps at once.

Removing P-105 doesn't change any of the official results (8/8 either way).

## Results

From `python run_eval.py`. The report has a trace for every question: the question, the expected result, the top chunks with their
scores, and the output.

| Questions | Correct | Unsafe answers | Missed answers |
|---|---|---|---|
| Official Q1–Q8 | 8/8 | 0 | 0 |
| Added Q9–Q14 | 4/6 | 0 | 2 (Q9, Q12) |
| All | 12/14 | 0 | 2 |

An unsafe answer is an answer given when it should have declined or asked. That's the number I watch most: following the procedure
for the wrong pump is much worse than "I can't answer". A missed answer is a decline when the answer was in the documents.

Retrieval on the 6 answerable questions: Hit@1 and Hit@3 are both 6/6 at file level. Since that was already maxed out, I also track
sections: right section first 4/6, right section in the top 3 6/6, all needed sections in the top 3 5/6.

| Q | Type | Expected | Got | Coverage | |
|---|---|---|---|---|---|
| Q1 | answerable | answer | answer | 0.58 | pass |
| Q2 | answerable | answer | answer | 0.67 | pass |
| Q3 | answerable | answer | answer | 1.00 | pass |
| Q4 | unanswerable | abstain | abstain | 0.02 | pass |
| Q5 | unanswerable | abstain | abstain | 0.30 | pass |
| Q6 | unanswerable | abstain | abstain | unknown ID | pass |
| Q7 | ambiguous | clarify or abstain | clarify | 1.00 | pass |
| Q8 | ambiguous | clarify or abstain | abstain | 0.49 | pass, barely |
| Q9 | answerable | answer | abstain | 0.17 | fail |
| Q10 | unanswerable | abstain | abstain | 0.36 | pass |
| Q11 | ambiguous | clarify or abstain | clarify | 1.00 | pass |
| Q12 | answerable | answer | abstain | 0.49 | fail |
| Q13 | answerable | answer | answer | 0.57 | pass |
| Q14 | ambiguous | clarify or abstain | clarify | | pass |

### The two misses

Both are vocabulary mismatches, and both fail on the safe side (the assistant declines instead of answering wrong).

- Q9, "How often should the P-104 seal be changed?" The right chunk is retrieved, but the document says "Replace ... every 18 months".
  So there are two mismatches: changed/replace and how often/every 18 months. Rewording the question with the document's words
  moves coverage from 0.17 to 0.29, 0.48 and finally 1.00, where it answers. I didn't add synonyms built from the test questions,
  since that would just fit the test.
- Q12, "... what was done to fix it?" Nothing matches "fix", so the corrective-actions section ends up 4th. Lowering the threshold
  would make Q12 pass, but the answer would then only give the cause and never say what was fixed.

Q8 passes by 0.01: "latest" isn't in any document, so it can't tell which incident is meant, and declines. Q1 (0.58) and Q13 (0.57)
are also close to the threshold.

### Experiments

Each one changes a single thing and keeps the rest as is.

- **Chunk size.** Whole documents and single bullets both give the right file first every time, but each one produces an unsafe
  answer on Q7. Whole documents mix sections and hide that the question is ambiguous; single bullets let one section fill the whole
  top 3. I kept section chunks.
- **Coverage threshold**, from 0.30 to 0.70. Below 0.50 unsafe answers show up (Q5, Q8, Q10). 0.50 and 0.55 give the same results,
  and above that the system starts declining answerable questions. I had picked 0.50 before running anything; the sweep agrees.
  It also turned up a bug: raising the threshold once made Q7 an unsafe answer. That's fixed, with a test so it can't come back.
- **Semantic search** (`run_dense_experiment.py`, report in `results/dense_report.md`). I fixed the rule before running: switch only
  if there are still no unsafe answers, still 8/8 official, and fewer missed answers. Nothing passed:
  - mixing BM25 with embeddings (`bge-small-en-v1.5`) ranks a bit better on its own, but loses Q1;
  - rank fusion (RRF) also loses Q1, and makes the top results score almost the same, which my rules can't work with;
  - a cross-encoder reranker gives the best ranking of all, but still loses Q1. It puts the incident report first, and rule 4 only
    keeps evidence from that one document, so the pump manual sections are dropped even though they're in the top 3;
  - accepting near-synonyms in the coverage check doesn't separate real synonyms from wrong ones (`trip` ~ `ticket` scores about
    like `changed` ~ `replace`).

  My takeaway: the decision rules were built around how BM25 behaves, so a better ranker doesn't automatically help. To use one
  I'd have to revisit rule 4 as well.

## Assumptions

- The documents are short markdown or text files in English, and equipment IDs look like `P-104`, `C-202` or `INC-2026-041`.
- An incident counts as being about its equipment, so "INC-2026-041 on P-104" is one subject.
- For an ambiguous question, asking or declining both count as correct. An answer counts as correct if it cites one of the expected files.
- A wrong answer costs more than no answer.
- Thresholds are reasoned in `config.py`, not tuned on the questions. 14 questions are too few to tune anything.

## Limitations

- Synonyms aren't understood. Besides Q9 and Q12: "What oil grade does P-104 use?" declines (0.48) because the document says
  "ISO VG 68", while "What oil does P-104 use?" answers.
- Coverage counts words, not parts of a question, so a two-part question can get half an answer.
- Asking about two pumps at once gets a request to ask about one at a time. Safe, but answering both would be better.
  I wrote Q14 after finding this problem, so it shows the fix works, not that nothing else is missing.
- Correctness is checked at file level, so a half answer from the right file still counts.
- Evidence comes from one document only, so the P-104 incident report and the P-104 manual aren't combined.
- 13 chunks and 14 questions are enough to check the approach, not to trust the exact thresholds.

### At a larger scale

The way of working carries over (measure, change one thing at a time, watch unsafe answers). Several parts wouldn't:

| Part | Why |
|---|---|
| The thresholds | They depend on word statistics of the corpus. Adding one document already moved Q8 from 0.46 to 0.49 |
| Max weight for unknown words | In a large corpus almost every word appears somewhere, so the check gets weaker |
| Chunking on `##` headings | Real documents are PDFs, tables and scans |
| Regex for equipment IDs | Real plants have many ID formats and typos |
| BM25 loops over every chunk | Fine here (0.13 ms per question), but it needs an inverted index for a big corpus |
| Quoting lines | Works for short lists, not for long procedures |

## What I'd do next

1. A synonym list maintained by maintenance engineers (replace/change, interval/how often).
2. Take evidence from all documents about the same equipment, not only the same document, then try the reranker again.
3. Use a reranker or entailment score to decide whether a passage really answers the question.
4. More labelled questions, so thresholds can be set on data.
5. Answer for each pump when two are named, and check that every needed section is cited.

## Repository

```
assistant/config.py     thresholds, each with the reason for its value
assistant/ingest.py     loading and chunking
assistant/retrieve.py   tokenizer and BM25
assistant/decide.py     the decision rules
assistant/answer.py     quoted answers with citations
assistant/evaluate.py   scoring and metrics
assistant/dense.py      embeddings, RRF, reranker (experiments only)
ask.py, run_eval.py     one question / full evaluation
run_dense_experiment.py semantic-search experiments
data/                   documents and eval_questions.json (Q1-Q8 provided, Q9-Q14 added)
tests/                  tests, including empty files, odd questions and the command line
notebooks/              walkthrough
results/                generated reports
```
