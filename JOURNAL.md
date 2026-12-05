# Journal — decisions, experiments, failures

Each entry: what I tried → what happened (with numbers) → why → what I decided.

### 0. Dataset: keep the provided set, add to it with a purpose  (Phase 0)
- Tried: compared three options: replace with public manuals, use the provided set as is, or keep it and extend it.
- Result: chose **keep + extend**. The provided 4 docs / 8 questions stay untouched and are reported on their own.
- Why: public manuals are long (the brief asks for short docs) and cost time without adding insight. The provided set is
  too small to stress retrieval (≈10 sections). Each addition targets one named failure mode: similar-equipment confusion
  (P-105 doc), vocabulary mismatch (Q9), wrong-source near-miss (Q10), entity ambiguity (Q11), multi-chunk answer (Q12).
- Decision: the extended set lives in `data/`. The original folder stays read-only.

### 1. Building the extended set  (Phase 0)
- Tried: copied the 4 docs into `data/docs/`, added `pump_p105_maintenance.md`, and generated `data/eval_questions.json`
  with a script, so Q1–Q8 are copied exactly (only a `set: official` tag is added). A check confirmed they're identical to the original.
- Design of the P-105 doc: **same section structure as P-104 but different numbers** (alarm 85 C / trip 95 C vs 80 / 92) and
  **grease instead of oil**. It's a deliberate decoy: lexically almost identical, factually different.
  It also turns Q7 ("temperature is high") from a 2-way into a 3-way ambiguity.
- Correction caught while writing: my first draft of Q12 ("corrective actions … and what oil was used") is answered entirely by
  *one* section (Corrective Actions mentions ISO VG 68). So it didn't test multi-chunk answers. I replaced it with
  "What caused the P-104 trip and what was done to fix it?", which needs Root Cause + Corrective Actions.
  Lesson: **check that each test question really exercises the failure mode it's labelled with.**
- I kept the original draft as **Q13, a control for Q12**. Same incident and similar wording, but answerable from one chunk.
  If Q13 passes and Q12 fails, the gap points to the multi-chunk problem rather than to retrieval in general.
- Each added question has a `failure_mode` field saying what it's meant to break.
- Edge-case fixtures (empty, whitespace-only, no headings) live in `tests/fixtures/`, outside the corpus, so they can't
  affect retrieval metrics.
- Setup: venv + `requirements.txt` (pytest only; BM25 will be hand-written, so no other dependencies).

### 2. Chunking: one chunk per markdown section, plus a contextual header  (Phase 1)
- Tried: a line-by-line markdown parser (no library). H1 → doc title; `##` → new section; files with no
  headings → paragraph chunks. Each chunk: `chunk_id, source, doc_title, section, text, entities`.
- Result: **13 chunks** of 20–52 words each (doc mode: 5 chunks, bullet mode: 28). Fixtures: empty and
  whitespace-only files skipped with a warning; the file without headings gives 2 paragraph chunks. 10/10 tests pass.
- Why sections, not fixed-size windows:
  1. The docs are already split by meaning. A section ("Lubrication & Seal Checks") is a coherent unit and
     is exactly what an operator would cite. A 200-character window would cut through the middle of
     "alarm threshold is 80 C, trip threshold is 92 C".
  2. Citations stay meaningful (`pump_p104_maintenance.md § Routine Maintenance` rather than "characters 400–600").
  3. Sizes come out naturally even (20–52 words), so no section is long enough to dilute relevance.
- Why a contextual header (index `title + section + body`, quote only `body`): the body of INC-2026-041
  "Root Cause & Contributing Factors" contains **neither "P-104" nor "trip"**. Indexed alone, it can't be found
  for "What caused the P-104 trip?". A test checks this fact.
- Why entities come from the **title**, not the body: the title says what a document is *about*. A body can
  mention other equipment in passing ("same coupling as P-104"), and tagging that document as a P-104 doc would
  break the entity filter later. Files without a usable title fall back to IDs found in the body.
- Small robustness details: read with `utf-8-sig` (a Windows BOM would otherwise hide the H1); sorted file
  order (same output on every run); bad files are logged and skipped, never raised.
- To check in Phase 2: Q2 says "March 14, 2026" but the doc says "2026-03-14", and the date is in the
  *Summary* chunk while the root cause is in a different chunk.

### 3. Retrieval: hand-written BM25, a stricter metric, two measured tokenizer changes  (Phase 2)
- Tried: BM25 (k1=1.5, b=0.75, textbook defaults, not tuned: 13 questions can't support honest tuning)
  with the Lucene IDF `ln((N-df+0.5)/(df+0.5)+1)`. Classic IDF goes negative for terms in more than half the chunks,
  which in a 13-chunk corpus would make matching "pump" *lower* a score. The tokenizer keeps IDs whole (`p-104`).
- **Finding 1: the brief's metric is maxed out.** File-level Hit@1 = 6/6 on the first run, but the trace showed
  the wrong *section* ranked first for Q2, Q9 and Q12. A metric stuck at 100% can't show improvement or regression,
  so I added `expected_sections` to the 6 answerable questions and report section-level hits as well:

  | Step (one change each) | file@1 | sec@1 | sec@3 | all_secs@3 |
  |---|---|---|---|---|
  | Baseline | 6/6 | 3/6 | 6/6 | 5/6 |
  | A: drop 1-letter tokens (`pump's`→`s` matched `mm/s`) | 6/6 | 3/6 | 6/6 | 5/6 |
  | B: + light stemming (4 suffix rules) | 6/6 | **4/6** | 6/6 | 5/6 |

  - A changed no metric but cleaned the signal: Q11's noise hit (1.92) disappeared, leaving the two pump
    sections clearly apart (4.67 / 4.62 vs 0.61). That separation is what the ambiguity check will rely on. Kept.
  - B: Q12 Root Cause went from not in top 3 → #1 (`caused`↔`Cause`); Q1's two needed sections are now #1 and #2.
    No unanswerable question got a stronger match. Kept. I wrote a 4-rule stemmer instead of using NLTK's Porter:
    no dependency, and each rule can be explained.
- **What's still wrong (and why, honestly):**
  - Q2: Summary still beats Root Cause (6.83 vs 5.25), because the question's *identifying* words (date `14`, `2026`)
    only appear in the Summary. BM25 can't tell which words identify the incident and which words state what is
    being asked. Plan: in Phase 3, answer from the top chunks of the same document, not only from #1.
  - Q9 (`changed` vs `Replace`) and Q12's Corrective Actions (`fix` vs `replaced/refilled`) are **synonym**
    mismatches. Stemming can't fix them. I did **not** add a synonym list built from these questions: that would be
    fitting the test set. This is the clearest case for the embeddings stretch experiment.
- Signals noted for Phase 3 (not acted on yet):
  - Q6: INC-2026-119 exists nowhere, yet INC-041 Root Cause scores 4.97. **A score threshold alone would answer this.**
  - Q8: the top result wins by a wide margin (2.98 vs 1.07), so a margin-based ambiguity check would *not* ask for
    clarification. It would answer INC-088, which happens to be the latest: right for the wrong reason.
  - Q10: the C-202 sections match 3–4 of 6 query terms, but they miss `trip` and `limit`, the words that matter.
    A plain "fraction of terms matched" coverage could let this through. Coverage should probably be IDF-weighted.
- A test caught my own mistake: the hand-computed BM25 score didn't match because my test chunks had section names
  ("S1") and **headings are part of the indexed length**. The code was correct and my test assumption was wrong. That's
  the reason to check a formula by hand at least once.

### 4. Decision gates: answer / clarify / abstain  (Phase 3)
- Built 7 ordered gates, each returning a reason: empty question → unknown ID → entity filter → evidence set →
  **coverage** → ambiguity → answer. Answers are **extractive**: copied lines, each with `[file § section]`.
- Key design: **IDF-weighted coverage** = Σ IDF(question words found in evidence) / Σ IDF(all question words).
  - Weighted, because Phase 2 showed Q10 matching the easy words (`compressor`) but not the ones that matter
    (`trip`, `limit`). Unweighted, Q10 scores 0.60 and gets answered. Weighted, it scores 0.36 and is declined.
  - A word found in **no** document gets the maximum IDF. Asymmetric on purpose: a missing "vendor part number"
    should count heavily against answering, because a wrong answer costs more than no answer.
  - Named IDs are excluded: gates 2–3 handle them, and after filtering they would always match.
- Evidence set = top chunk + same-document chunks scoring ≥ 50% of it. Q2 now quotes the real root cause
  (drain-plug weep) from a second section, although Summary ranks #1. This solves the problem noted in entry 3.
- Ambiguity = no ID named, and a chunk about *different equipment* scores ≥ 80% of the top AND has enough coverage
  itself. An incident counts as its equipment, so "P-104 notes" vs "P-104 incident" isn't treated as ambiguous.
- Results, one change per row (thresholds set before the first run and never changed):

  | Step | official | extended | Changed |
  |---|---|---|---|
  | First run | 7/8 | 3/5 | Q1, Q9, Q12 decline (all fail safe) |
  | Fix A: stemmer `used`→`use` (4-letter `-ed` words) | **8/8** | 3/5 | Q1 0.43→0.58 ✓; Q13 0.50→0.57 (off the threshold); Q5 0.28→0.30 still declined |
  | Fix B: `done` added to stopwords (list already had do/does/did/doing) | 8/8 | 3/5 | Q12 0.32→0.49, still declined |

  Both fixes are **general bugs**: I'd fix them if I saw them in any text. Test I used: "is this fix about the
  language, or about this question?"
- **Remaining failures, with root causes:**
  - Q9 (`changed` vs "Replace", cov 0.17) and Q12 (`fix` vs "replaced/refilled", cov 0.49): **vocabulary mismatch
    (synonyms)**. Both fail *safe*: they decline instead of answering wrong. No synonym list built from the questions.
  - **Strongest finding: Q12 (should answer) and Q8 (should not) both score 0.49.** No coverage threshold can separate
    them. Lowering the threshold to 0.49 would "fix" Q12 and break Q8. This is where keyword evidence runs out,
    not a tuning problem.
- Fragile passes (be upfront about them in the walkthrough):
  - Q8 declines at 0.49 because "latest" appears in no document. That's the right result for a defensible reason (the
    system can't resolve "latest"), but it is 0.01 from flipping.
  - Q13 at 0.57 and Q1 at 0.58 are close to the threshold. Phase 4 sweeps the threshold to show how sensitive this is.
- Known output trade-off: if a question word matches a section *heading*, the whole section is quoted (Q1 also shows
  the seal-flush line). That's noise, but nothing is made up.
- **Decision on Q8 (made with the user): leave it declining.** Options were (1) keep declining because "latest" can't
  be resolved from the evidence, (2) add a rule to ask "which incident?" for broad questions with no named ID,
  (3) answer by date (INC-2026-088, July). Chose (1): honest about what the system can't do, and it adds no rule written
  for one question. It's reported as a fragile pass (0.49 vs threshold 0.50).
- Test that matters most: **every quoted line is a substring of its chunk** for all 13 questions. That's the grounding
  guarantee, written as a test. 46 tests pass.

### 5. Evaluation harness, and the bug the threshold sweep found  (Phase 4)
- Built `assistant/evaluate.py` (one shared definition of "correct") and `run_eval.py` (per-question traces, metrics,
  two experiments → `results/eval_report.md`, no timestamp, so re-runs give identical files).
- "Correct" for an answer = the right behaviour **and** it cites an expected file. Besides accuracy I report
  **unsafe answers** (answered when it should have declined or clarified), the number that matters most in operations,
  and **missed answers** (the cost of caution).
- **Result at default settings: 11/13 (official 8/8, extended 3/5), 0 unsafe answers, 2 missed (Q9, Q12).**
  Hit@1 (file) 6/6 · Hit@3 6/6 · sec@1 4/6 · all needed sections in top 3: 5/6.
  Abstention precision 7/9 (the 2 extra declines are Q9/Q12), recall 7/7.
- **Finding: the sweep exposed a coupling bug.** First sweep: at MIN_COVERAGE ≥ 0.55, Q7 changed from *clarify* to an
  **unsafe answer**. Being stricter made the system less safe.
  - Root cause: the ambiguity gate also required each competing option to pass MIN_COVERAGE, but it scored the
    competitor on **one chunk** (C-202: 0.53) and the top option on its **whole evidence set** (P-104 Summary + Root Cause: 1.00).
    At 0.55 the competitor dropped out, the clarification disappeared, and the system answered about P-104 alone.
  - Fix: decide ambiguity on retrieval strength only ("BM25 can't tell these apart"). Coverage already guards
    whether the question has evidence at all. Default results unchanged (8/8, 3/5, 0 unsafe).
  - The sweep afterwards is sensible: below 0.50 unsafe answers appear (Q8, Q10, Q5); **0.50–0.55 is a stable
    plateau** with 0 unsafe and 8/8 official; above that, missed answers grow (Q1, Q13, Q2). 0 unsafe at every value ≥ 0.50.
  - Locked in with a regression test: raising the threshold must never add an unsafe answer.
  - Lesson: **a sensitivity sweep isn't just for picking a number. It tests whether the system behaves the way you think.**
- **Chunking experiment (only chunk mode changed): both alternatives create an unsafe answer on Q7**, in opposite ways:
  - `doc` (5 chunks, too large): the P-104 incident as one chunk collects `operators` + `temperature` + `high` from
    **three different sections** and beats the compressor 2.52 vs 1.36. Mixing sections makes one document look like a
    clear winner and **hides the ambiguity**.
  - `bullet` (28 chunks, too small): every compressor bullet carries the same heading, so **one section fills all
    3 top slots** and the P-104 option is pushed out. The ambiguity becomes invisible.
  - Section chunks (default) are the only mode with 0 unsafe answers. This is the brief's hint ("small chunks lose
    context, large ones dilute relevance") shown in real data, with the cost showing up in *safety*, not retrieval:
    Hit@1 is 6/6 in all three modes. Possible fix for bullet mode (not built): limit the top-k to one chunk per section.
