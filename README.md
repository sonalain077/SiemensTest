# Evidence-Grounded Document Assistant

A small, local assistant over short operational documents (pumps, compressors, incident reports). For each question it does
exactly one of three things, and says why:

- **Answers**, quoting the documents word for word with a `[file § section]` citation.
- **Asks which one you mean** when the question fits several pieces of equipment.
- **Declines** when the documents don't hold enough evidence.

No LLM, no paid API, no external service, no heavy framework. Plain Python and `pytest`. Deterministic: the same input gives the same output.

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

**Where to look first:** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) is a 5-minute walkthrough that runs the real code (also as
[`walkthrough.html`](notebooks/walkthrough.html) without the code). [`JOURNAL.md`](JOURNAL.md) is the decision log: what I tried, the numbers, why, what I decided.

## Setup and run

Python 3.10+ (developed and tested on 3.13). The core needs only `pytest`.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt    # Windows
# python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt   # macOS / Linux

python ask.py "What oil does P-104 use?"      # one question
python ask.py --all                           # every eval question, one line each
python run_eval.py                            # traces + metrics -> results/eval_report.md
python -m pytest -q                           # 82 tests (+6 optional dense tests, skipped without fastembed)
```

Optional, not needed for anything above: `pip install -r requirements-dense.txt` then `python run_dense_experiment.py`
(semantic-search experiment, downloads a 65 MB model once); `pip install -r requirements-notebook.txt` to re-run the notebook.

## How it works

```
question ─► tokenize ─► BM25 over section chunks ─► ordered gates ─► answer | clarify | abstain
              (IDs kept whole)   (hand-written)        (each gate returns a reason)
```

**Chunking.** One chunk per markdown section (13 chunks from 5 documents), each keeping `source`, `section`, `doc_title` and the equipment IDs
of the document. The index sees `title + section + body`, but only the body is quoted: the incident's root-cause section never names the pump,
so without the title it could not be found for "what caused the P-104 trip?". Files without headings fall back to paragraphs; empty files are skipped with a warning.

**Retrieval.** Lexical BM25 (k1 = 1.5, b = 0.75, textbook defaults, not tuned), written by hand (about 40 lines, checked against a hand-computed score in the tests).
The tokenizer keeps IDs whole (`p-104`, not `p` + `104`) and uses a 4-rule stemmer. Lexical rather than embeddings because the exact tokens decide here
(`P-104` vs `P-105`, `80 C` vs `85 C`), and every score shows which words matched. No embedding model is used by the assistant; I tested one as an experiment (below).

**Decision gates**, in this order (`assistant/decide.py`; every threshold is in `assistant/config.py` with its justification):

| # | Rule | Outcome |
|---|---|---|
| 1 | The question has no content words | abstain |
| 2 | It names an ID that no document mentions | abstain |
| 2b | It names more than one piece of equipment | clarify (ask one at a time) |
| 3 | It names a known ID: keep only chunks about that equipment | filter |
| 4 | Evidence = top chunk + strong chunks (≥ 50% of its score) from the same document | build |
| 5 | **Coverage** < 0.50 | abstain |
| 6 | No ID named, and different equipment scores ≥ 80% of the top | clarify |
| 7 | Otherwise | answer, extractive, with citations |

*Coverage* = Σ IDF(question words found in the evidence) / Σ IDF(all question words). It is IDF-weighted because the words that matter (`trip`, `limit`, `vendor`) are rare,
and a word that appears in no document counts at the maximum IDF: a wrong answer costs more than no answer.
Why coverage and not a minimum BM25 score: a score measures how well a passage *matches*, not whether the question is *answered*. The unanswerable Q5 (vendor part number)
outscores five of the six answerable questions; the strictest score threshold with zero unsafe answers still answers only 1/6 answerable questions, coverage answers 4/6 (report §3.3).

## Data

The provided documents and questions (Q1–Q8) are kept unchanged in `Evidence_Grounded_Assistant_Dataset/` and reported separately. I extended them in `data/`,
each addition targeting one named failure mode: a look-alike document `pump_p105_maintenance.md` (same structure as P-104, different numbers, grease instead of oil), and Q9–Q14
(synonyms, wrong-source near-miss, entity ambiguity, answer spanning two sections, a single-section control for it, two named equipment IDs).
Reasoning in JOURNAL entries 0–1. Measured: removing P-105 changes no official result (8/8 either way).

## Results

Default settings; `python run_eval.py` regenerates everything, including a trace per question (question, expected result, top chunks with scores, output) in [`results/eval_report.md`](results/eval_report.md).

| Set | Behaviour correct | Unsafe answers | Missed answers |
|---|---|---|---|
| Official Q1–Q8 | **8/8** | 0 | 0 |
| Extended Q9–Q14 | 4/6 | 0 | 2 (Q9, Q12) |
| All | 12/14 | **0** | 2 |

*Unsafe answer* = answered when it should have declined or clarified. I treat it as the main metric: acting on a procedure for the wrong equipment costs far more than a "can't answer".
*Missed answer* = declined when the answer was in the documents.

**Retrieval, answerable questions (6):** Hit@1 6/6, Hit@3 6/6 on the right file (the brief's metric). It was already saturated, so I added section-level hits:
right section first 4/6, right section in the top 3 6/6, every needed section in the top 3 5/6. Abstention (counting clarify as not answering): precision 8/10, recall 8/8.

| Q | Type | Expected | Got | Coverage | Result |
|---|---|---|---|---|---|
| Q1 | answerable | answer | answer | 0.58 | pass |
| Q2 | answerable | answer | answer | 0.67 | pass |
| Q3 | answerable | answer | answer | 1.00 | pass |
| Q4 | unanswerable | abstain | abstain | 0.02 | pass |
| Q5 | unanswerable | abstain | abstain | 0.30 | pass |
| Q6 | unanswerable | abstain | abstain | unknown ID | pass |
| Q7 | ambiguous | clarify / abstain | clarify | 1.00 | pass |
| Q8 | ambiguous | clarify / abstain | abstain | 0.49 | pass (fragile) |
| Q9 | answerable | answer | abstain | 0.17 | **fail** |
| Q10 | unanswerable | abstain | abstain | 0.36 | pass |
| Q11 | ambiguous | clarify / abstain | clarify | 1.00 | pass |
| Q12 | answerable | answer | abstain | 0.49 | **fail** |
| Q13 | answerable | answer | answer | 0.57 | pass |
| Q14 | ambiguous | clarify / abstain | clarify | n/a | pass (by design choice) |

### Misses and their root causes

Both failures are **vocabulary mismatch** (the brief's category) and both fail *safe*: they decline, they don't answer wrongly.

- **Q9** "How often should the P-104 seal be *changed*?" The right chunk is retrieved (rank 2), but the document says "*Replace* … *every 18 months*". Two separate mismatches, and each alone
  keeps coverage below 0.50. Confirmed with probes on the unchanged system: reword the question with the document's vocabulary and coverage goes 0.17 → 0.29 → 0.48 → 1.00 (answer).
  Chunking, threshold and ambiguity were ruled out with numbers (JOURNAL entry 6).
- **Q12** "… what was done to *fix* it?" `fix` matches nothing, so the corrective-actions section ranks 4th. Lowering the threshold would "pass" it by file, but the answer would never say what was fixed (a false pass).
- **Fragile passes:** Q8 declines at 0.49 against a 0.50 threshold ("latest" appears in no document, so the system cannot resolve it; I decided to keep it declining rather than add a rule for one question).
  Q1 (0.58) and Q13 (0.57) are close to the threshold.

### Experiments (each changes one variable)

| Experiment | Result | Decision |
|---|---|---|
| Chunk size: section vs whole document vs bullet | Hit@1 6/6 in all three, but whole-document and bullet chunks each create 1 unsafe answer (Q7): pooled sections hide the ambiguity, or one section fills the top 3 | keep sections |
| Coverage threshold 0.30–0.70 | Below 0.50 unsafe answers appear (Q5, Q8, Q10); 0.50–0.55 is a stable plateau with 0 unsafe; above, missed answers grow. The sweep also exposed a bug (a stricter threshold made Q7 *less* safe), fixed and covered by a regression test | keep 0.50, chosen by reasoning before the sweep |
| Dense / hybrid retrieval (`bge-small-en-v1.5`; score fusion, rank fusion RRF, and a cross-encoder reranker), rule fixed before running | Hybrid ranks better alone (right section first 4/6 → 5/6) but loses official Q1 end to end, and so does RRF, which also flattens the score ratios the gates read (runner-up at 0.99 of the top vs 0.76 with BM25); the reranker gives the best retrieval of all (every needed section in the top 3: 6/6) yet also loses Q1, because the gates keep evidence from the top chunk's document only and it puts the incident report first; semantic coverage at the calibrated bar changes nothing; no similarity bar separates real synonyms from nonsense (`trip ≈ ticket`); cosine as an abstain signal keeps 1/6 answerable questions | keep BM25 + lexical coverage |

The lesson of the last row: similarity answers "is this about the same thing?", while abstaining needs "does this contain the answer?". A second lesson: the gates were designed around BM25's behaviour, so these runs test whether a retriever fits this decision layer, not which retriever is best in general. Details in [`results/dense_report.md`](results/dense_report.md) and JOURNAL entry 8.

## Assumptions

- Documents are short markdown or text files, in English; equipment IDs look like `P-104`, `C-202`, `INC-2026-041`.
- An incident counts as its equipment ("INC-2026-041 on P-104" is one subject, not two).
- For ambiguous questions, either asking or declining counts as correct. An answer counts as correct if it cites an expected *file*.
- A wrong answer costs more than no answer, so the design leans toward declining.
- Thresholds are set by reasoning and justified in `config.py`, not fitted to the questions. 14 questions cannot support tuning.

## Limitations

- **Synonyms and phrasing** are not understood (Q9, Q12). Example outside the eval set: "What oil *grade* does P-104 use?" declines (0.48), because the document says "ISO VG 68", although "What oil does P-104 use?" answers.
- **Coverage counts words, not question parts**, so a two-part question can receive half an answer.
- **Two named equipment IDs** make the assistant ask for one at a time (gate 2b). Safe, but conservative: answering for both would be better. Q14 measures this policy, and it was written after the defect was found.
- **"Correct" is judged at file level**, so a half-answer from the right file can pass; section-level hits are reported next to it, and a stricter "cites every needed section" rule is not yet in the main report.
- **Small corpus**: 13 chunks and 14 questions validate the approach and the method, not the numbers.

### What changes at scale

The method carries over (measure, one variable at a time, report unsafe answers, fix the decision rule before testing). These parts would not:

| Part | Why |
|---|---|
| `MIN_COVERAGE`, `AMBIGUITY_RATIO` | They depend on IDF, so on corpus size and content (adding one document moved Q8's coverage from 0.46 to 0.49). Recalibrate on a larger labelled set |
| "Absent word = maximum IDF" | In a big corpus almost every word exists somewhere, so the gate gets easier to pass |
| Chunking by `##` headings | Real documents are PDFs, tables and scans without clean headings |
| Regex equipment IDs | Real plants have many ID formats, aliases and typos |
| Linear BM25 scan | Needs an inverted index |
| Extractive answers | Fine for short bullet lists; long procedures need synthesis |

## Next steps (not built)

1. A glossary of synonyms maintained by maintenance engineers (replace / change, interval / how often): precise and auditable.
2. Build evidence from the same *equipment* rather than the same *document* (the reranker experiment shows why), then retest the reranker.
3. Use a cross-encoder or entailment score for "does this passage answer the question?", the question the abstain gate actually asks (tested here only as a reorderer).
4. A larger labelled question set, so semantic thresholds can be calibrated honestly.
5. Answer per named equipment instead of asking for one at a time; report "cites every needed section" in the main eval.

## Repository

```
assistant/config.py     every threshold, each with a justification
assistant/ingest.py     load + chunk by section, attach metadata
assistant/retrieve.py   tokenizer + BM25
assistant/decide.py     the gates
assistant/answer.py     extractive answers with citations
assistant/evaluate.py   scoring rules and metrics
assistant/dense.py      optional: hybrid index + semantic coverage (experiment only)
ask.py, run_eval.py     one question / full evaluation
run_dense_experiment.py optional experiment -> results/dense_report.md
data/                   working corpus and eval_questions.json (Q1-Q8 provided, Q9+ added, tagged by `set`)
tests/                  edge cases (empty and odd files, odd questions, CLI), gates, scoring, regression guards
notebooks/              presentation walkthrough
JOURNAL.md              decision log (entries 0-9)
PLAN.md, CLAUDE.md      the plan I worked from, and the working rules
```

`Evidence_Grounded_Assistant_Dataset/` is the untouched original.
