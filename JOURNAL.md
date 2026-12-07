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

### 6. Miss analysis: a root cause for every failure, confirmed by experiment  (Phase 5)
- **Method.** For each failure, go through the brief's four categories in order (chunking → ranking/vocabulary →
  threshold → ambiguity) using the trace, and rule each one out with a number. Then confirm what's left with a
  **probe**: the same question reworded in the documents' own vocabulary, run through the *unchanged* system. Probes
  are not added to the eval set and change no code. They only isolate the cause. To reproduce: `python ask.py "<probe>"`.
- **Root causes at a glance** (failures and fragile passes):

  | Q | Outcome | Root cause | Evidence |
  |---|---|---|---|
  | Q9 | FAIL, safe (declined) | vocabulary mismatch ×2 | `changed`↔"Replace", `how often`↔"every 18 months"; probes 0.17 → 0.48 → 1.00 |
  | Q12 | FAIL, safe (declined) | vocabulary mismatch → ranking | `fix`↔"Replaced/refilled"; Corrective Actions ranks **#4**, outside the top 3 |
  | Q8 | fragile pass (0.49) | ambiguity (time: "latest") | no document says "latest"; 0.01 from flipping (entry 4) |
  | Q1 | fragile pass (0.58) | vocabulary mismatch, survived | `grade`↔"VG" (VG *is* "viscosity grade"), `limits`↔"threshold" |
  | Q13 | fragile pass (0.57) | function words | `followed`, `used` not in the evidence |
  | Q7 | pass (fails only in the chunking experiment) | chunking | doc/bullet chunks hide the ambiguity (entry 5) |

  All four of the brief's categories appear. The two real failures share one cause, and both fail **safe**.

- **Deep dive: Q9 "How often should the P-104 seal be changed?"** Expected: answer from `Routine Maintenance`.
  Got: abstain, coverage 0.17, missing `often`, `changed`.
  ```text
  1. 2.59  pump_p104_maintenance.md § Lubrication & Seal Checks  matched=['p-104', 'seal']
  2. 2.27  pump_p104_maintenance.md § Routine Maintenance         matched=['p-104', 'seal']
  3. 2.05  incident_inc_2026_041_p104.md § Corrective Actions Taken  matched=['p-104', 'seal']
  ```
  1. *Chunking?* No. The answer line "Replace mechanical seal cartridge every 18 months…" sits whole in one chunk.
  2. *Ranking?* Not the blocker. Routine Maintenance is #2, from the same document as #1, so it **is** in the evidence set.
     The right text was retrieved.
  3. *Threshold?* No. Passing it needs MIN_COVERAGE ≤ 0.17, which would also answer Q5 (0.30), Q10 (0.36) and Q8 (0.49):
     three unsafe answers to win one.
  4. *Ambiguity?* No. P-104 is named, so gate 6 never runs.
  5. *Vocabulary.* `changed` and `often` appear in **no** document, so each gets the maximum IDF (3.33) while `seal`
     gets 1.39: coverage = 1.39 / (1.39 + 3.33 + 3.33) = 0.17. Probes, unchanged system:

     | Wording | Coverage | Decision | Routine Maintenance rank |
     |---|---|---|---|
     | How often should the P-104 seal be **changed**? (Q9) | 0.17 | abstain | #2 |
     | **When** should the P-104 seal be **changed**? (drops `often`) | 0.29 | abstain | – |
     | How often should the P-104 seal be **replaced**? (fixes the synonym) | 0.48 | abstain | #1 |
     | How often should the P-104 **mechanical** seal be **replaced**? | 0.57 | answer | #1 |
     | **When** should the P-104 seal be **replaced**? (fixes both) | 1.00 | answer | #1 |

     **Two separate mismatches, and each one alone keeps Q9 below 0.50:** a synonym (`changed`/"Replace") and question
     phrasing (operators ask "how often", documents say "every 18 months").
  - Fixes considered:
    - Synonym list built from the questions: rejected, because it fits the test set. In a real plant, a glossary
      maintained by maintenance engineers (change/replace/swap, how often/interval) would be legitimate, because it
      comes from the domain, not from the test.
    - Adding `often` to the stopwords: rejected. It isn't a function word, and the measured effect is 0.17 → 0.29, so
      Q9 still fails.
    - Lowering the threshold: rejected (three unsafe answers, above).
    - Embeddings (stretch): the only option that targets both mismatches by design. It has to be measured on Q5/Q10 too,
      because "close in meaning" also makes near-misses look answerable.
  - This is the visible price of a deliberate choice (entry 4): words absent from every document get the *maximum*
    weight, so question-phrasing words count against answering. That trades missed answers for zero unsafe ones.
  - Decision: Q9 stays a reported failure, labelled **vocabulary mismatch**.

- **Q12, the more important finding: lowering the threshold would give a wrong-half answer.**
  - `fix` matches nothing, so `Corrective Actions` shares only `p-104`/`trip` with the question (both from its title)
    and ranks **#4 (1.62)**, behind a pump-manual chunk.
  - At MIN_COVERAGE 0.45 the sweep shows "Q12 ✓", but the answer then quotes Root Cause + Summary and **never says what
    was done to fix it**. The eval counts it correct only because it checks the cited *file*. **That ✓ is a false pass.**
  - The Q13 control (same incident, says "corrective actions") passes, which confirms that retrieval works when the
    vocabulary matches. Label: **vocabulary mismatch causing a ranking miss**.
  - Probe "What caused the P-104 trip and what *corrective actions were taken*?" → answer at 0.77, but it quotes only
    Corrective Actions. Root Cause (3.62) falls below SUPPORT_RATIO × 8.00 = 4.00. The trace shows `missing=['caused']`;
    the answer the user sees doesn't.
  - **New limitation: coverage counts words, not question parts.** It can't tell that one half of a two-part question
    has no evidence.
- **Hypotheses from the plan, checked rather than assumed:**
  - Q2 date format: *partly true*. The tokenizer splits `2026-03-14` into `2026/03/14`, so `14` and `2026` still match
    and only `march` (doc: `03`) is lost: 0.67, versus 1.00 for the probe written with the ISO date. The second hypothesis,
    that the date and the root cause sit in different chunks, is confirmed (Summary #1, Root Cause #2) and already handled
    by the evidence set (entry 4).
  - Q1 needs two sections: *confirmed* (Lubrication #1, Envelope #2, both in the evidence).
  - Q5, a near-miss that a score threshold would let through: *confirmed, more strongly than expected*. Its top BM25
    score (9.05) is higher than every answerable question except Q3. New report §3.3 puts numbers on it: the strictest
    **score** threshold with zero unsafe answers still answers **1/6** answerable questions, while **coverage** answers
    **4/6**. This is the evidence for dropping the plan's `MIN_SCORE` gate, which was never built (Phase 3 used coverage only).
  - Q8 ("latest"): decided with the user in entry 4.
- Decision: **no behaviour change in Phase 5** (metrics identical: 11/13, 0 unsafe). Two scoring and design questions
  for the user are listed at the end of entry 7.

### 7. Edge cases: the checklist was covered; probing past it found one real defect  (Phase 6)
- Tried: mapped the plan's checklist (empty file, whitespace-only, no headings, empty corpus, empty / stopword-only /
  nonsense question, k > #chunks) to existing tests. All were already covered in Phases 1–3, and the map is in the
  docstring of `tests/test_edge_cases.py`. Then I probed **past** the checklist and added tests for what it missed:
  - Odd corpora: an existing but empty folder, a file with undecodable bytes (replaced, not raised), `.pdf`/`.docx` in
    the folder (ignored), and a corpus of *only* the odd fixtures, which still answers a CT-301 question with a citation.
  - 15 odd questions through the **whole** pipeline (decide + render): control bytes, Japanese text, HTML, SQL-like
    text, a 5,000-word question, an unknown ID next to a known one. All return a clean status and reason.
  - The real user boundary: `python ask.py ""` exits 0 and prints ABSTAIN. A unit test can pass while the CLI crashes.
- Result: 55 → **77 passing + 1 expected failure**. No behaviour change: report identical, 11/13, 0 unsafe.
  Side fix: the report is now written with `\n` line endings, so it is byte-identical on Windows and Linux.
- **Defect found: two IDs named → a silently incomplete answer.** "What are the alarm thresholds of P-104 and P-105?"
  answers with the **P-105 line only**, and the reason says "Evidence holds 100%".
  - Why: the evidence set is the top chunk's document only (entry 4), and named IDs are left out of coverage because
    gate 3 handles them, so nothing checks that *every* named ID made it into the evidence. No eval question names two
    IDs, so the metrics never saw it. That's a gap in my test set, not only in the code.
  - Kept visible as a **strict xfail** test. It documents the limitation, and the day it's fixed the test turns XPASS
    and fails, which forces removing the marker. Not fixed yet, because there are real options (below).
- Smaller limitations, recorded and not acted on (each fix would be a new rule written for a case not in the eval set):
  - One-word topic questions: "pump" gets an answer (the P-104 incident summary, because the P-105 chunk scores 0.72×
    the top, under the 0.8 ambiguity ratio). Coverage on a one-word question is trivially 100%.
  - Non-ASCII questions get "no content words" because the tokenizer is English-only. Safe, but the reason could be clearer.
- **Open decisions for the user** (from entries 6–7):
  1. *Two named IDs:* (a) build the evidence from the best chunk per named ID, (b) ask the user to ask one at a time
     (clarify), or (c) leave it as a documented limitation. Either fix should come with a new extended question (Q14) that
     targets it.
  2. *Scoring strictness:* an answer currently counts as correct if it cites an expected *file*. Requiring every
     expected *section* would turn the false Q12 pass at 0.40–0.45 into the failure it really is. Defaults are unchanged
     (all passing answers already cite their sections).

### 8. Stretch: dense and hybrid retrieval, judged by a rule fixed in advance  (Stretch)
- Question: does semantic matching fix the remaining failures (synonyms)? Phase 5 predicted it wouldn't by retrieval
  alone, because for Q9 the right chunk was already retrieved and the *lexical coverage gate* rejected it.
- Setup: `fastembed` (ONNX, no PyTorch) + `BAAI/bge-small-en-v1.5` (384-d, 65 MB, chosen once, before running).
  Optional (`requirements-dense.txt`); the core never imports it. Deterministic: two runs give a byte-identical report.
  Two separate components, so each effect is measured alone:
  - `HybridIndex`: *which chunks are retrieved*. Score = 0.5 × BM25/max + 0.5 × min-max-scaled cosine (not tuned).
    Linear fusion, not RRF, because the gates compare score *sizes* and RRF keeps only ranks. A test checks that
    alpha = 1 reproduces BM25 exactly, decision by decision.
  - `SemanticDecider`: *whether the evidence is sufficient*. A missing question word counts as found if an evidence
    word has cosine ≥ SEMANTIC_MATCH, and each accepted pair is written into the reason (`changed≈replace 0.77`).
    A test checks that an unreachable bar reproduces the lexical gate exactly.
- **SEMANTIC_MATCH calibrated before looking at the eval**, on generic word pairs: synonyms 0.78–0.96, unrelated
  0.57–0.68, **antonyms 0.63–0.79**. Antonyms are the danger (an "alarm" limit is not a "trip" limit), so the bar is 0.80.
- **Decision rule, written before running:** replace BM25 only if 0 unsafe AND 8/8 official AND fewer missed answers,
  with every answer citing all the sections it needs.
- Results (`results/dense_report.md`):

  | Retrieval alone (top 3, no gates) | file@1 | sec@1 | other-equipment chunks |
  |---|---|---|---|
  | BM25 | 6/6 | 4/6 | 1/27 |
  | hybrid | 6/6 | **5/6** (Q9 → Routine Maintenance #1) | 2/27 |
  | dense | 5/6 | 2/6 | 3/27 (Q10: P-105's trip limit for a C-202 question) |

  | End to end | Official | Extended | Unsafe | Missed |
  |---|---|---|---|---|
  | BM25 + lexical (baseline) | 8/8 | 3/5 | 0 | 2 (Q9, Q12) |
  | BM25 + semantic (0.80) | 8/8 | 3/5 | 0 | 2, no change |
  | hybrid + lexical / semantic | **7/8** | 3/5 | 0 | 3 (**Q1** lost) |
  | dense + lexical / semantic | **7/8** | 3/5 | 0 | 3 (**Q1** lost) |

  - Hybrid ranks *better* on its own (sec@1 5/6) but does *worse* end to end. For Q1, the incident's narrative chunks
    (Corrective Actions, Summary) are semantically closer to "oil… bearing temperature… trip" than the dry Operating
    Envelope list that holds the numbers. The Envelope drops out of the top 3 and coverage falls 0.58 → 0.36.
    Root cause: **ranking**. Embeddings reward "about the same topic", not "contains the fact".
  - Dense alone favours the short incident Summary for almost everything (Q1, Q12, Q13). It also mixes up equipment
    more often (1 → 3 foreign chunks). The entity filter (gate 3) removes them; without it, dense would cite the wrong pump.
  - Semantic coverage at 0.80 changes no outcome, and it already accepts a **wrong** pair: `grade≈level 0.80`
    (oil grade ≠ oil level).
  - **Sweep of SEMANTIC_MATCH:** at **0.75**, BM25 + semantic fixes Q9 (`often≈every 0.78`, `changed≈replace 0.77`)
    with 0 unsafe answers, which *would* pass the rule. At **0.70** it accepts nonsense: `trip≈ticket 0.72`,
    `limit≈load 0.74` (Q10 becomes unsafe), `fix≈plug 0.72` (Q12 answered from the wrong half), and `latest≈brief 0.70`
    (Q8 unsafe in hybrid). Real synonyms (0.75–0.78) sit just above nonsense (0.70–0.74) and *inside* the antonym band,
    and a wrong match (`grade≈level`) scores above them. **No bar separates good matches from bad ones.**
  - **Cosine as the abstain signal:** zero unsafe answers needs cosine > 0.81, which keeps **1/6** answerable questions.
    That's as bad as the BM25 score and worse than coverage (4/6). Q10 (unanswerable) scores 0.81, above Q2 (0.80).
    Prediction confirmed: cosine measures *topic*, not *presence of the answer*.
- Decision, by the rule: **no variant qualifies at its pre-set settings. BM25 + lexical coverage stays.**
  - Hybrid and dense lose an official question.
  - Semantic coverage at 0.80 gains nothing.
  - Semantic coverage at 0.75 would qualify, but 0.75 was found *by looking at the test results*. It sits inside the
    antonym band, 0.05 away from an unsafe answer. Adopting it would be fitting a threshold to Q9, so I report it as
    the tempting result and don't adopt it.
  - The code stays (optional), as the evidence for this decision.
- What would actually address it (next steps, not built):
  1. A glossary curated by maintenance engineers (replace/change, interval/how often): precise, auditable, domain-owned.
  2. A model trained for "does this passage *answer* the question" (cross-encoder reranker / NLI), which is the
     question the abstain gate actually asks.
  3. A larger labelled question set, so a semantic threshold could be calibrated honestly. 13 questions can't support it.
- Lesson: **semantic similarity answers "is this about the same thing?"; abstention needs "does this contain the
  answer?".** On this corpus the near-misses (Q5, Q10) are exactly the questions where those two differ.

### 9. Two named equipment IDs: ask one at a time (gate 2b)  (decision with the user, after Phase 6)
- Problem (entry 7): "What are the alarm thresholds of P-104 and P-105?" answered about **P-105 only**, reporting 100 %.
  Evidence is built from one document, and nothing checked that *every* named ID got its answer. The 13 eval questions
  never named two IDs, so the metrics couldn't see it. First step: **Q14** (extended set) reproduces it.
- Options and trade-offs (the user chose b):
  - (a) best chunk per named ID, answer for both: the most useful, but it changes how evidence is built, in the core
    of the gates, validated by one question.
  - **(b) clarify: "ask about one at a time": chosen.** Never a half-answer; the rule is five lines and sits in front of
    everything else, so it can't interact with the other gates.
  - (c) document only: leaves the unsafe behaviour in place.
- Rule: after the unknown-ID check, count the **distinct pieces of equipment** among the named IDs; more than one → clarify.
  An incident ID stands for its equipment, so "INC-2026-041 on P-104" is **one** subject and still answers, while
  "P-104 and INC-2026-088" (a C-202 incident) is two. Counting IDs instead of equipment would have been a bug; tests cover
  both directions. Called "gate 2b" so existing gate numbers in reports and notes stay valid.
- Result (nothing else changed, one variable):

  | | official | extended | all | unsafe |
  |---|---|---|---|---|
  | Before, with Q14 added | 8/8 | 3/6 | 11/14 | **1 (Q14)** |
  | After, gate 2b | 8/8 | **4/6** | **12/14** | **0** |

  Every other row of the report is identical, including the threshold sweep (0 unsafe from 0.50 up) and the dense/hybrid
  conclusions (entry 8). Tests: 77 + 1 expected failure → 86 passing; the expected-failure test became a real one.
- Honest caveats:
  - **Q14 measures a policy, not a property of the question.** The ideal answer is both thresholds; I accept "clarify" because
    of the choice above. It's listed as `ambiguous` with that explained in its note. Option (a) stays the better long-term
    behaviour and is named as a next step.
  - It's conservative: any question naming two pieces of equipment is declined, even one that could be answered from a single
    document. Fewer missed answers would need (a).
  - It only sees IDs. "Compare the two pumps" names no ID and falls to the ambiguity gate instead.
  - Q14 was written *after* finding the defect, so passing it proves the fix works, not that the system is complete.
- **Deferred on purpose (user's call): stricter scoring** (an answer counts only if it cites every expected section). It would
  turn the false Q12 pass at thresholds 0.40–0.45 into a failure. No defaults change, so it waits.

### 10. Write-up (README) and one example that didn't work  (Phase 7)
- Wrote `README.md` from measured numbers only (re-ran `ask.py --all`, the test count, and every example command before quoting it).
- **Found while checking the examples:** the command I had put in CLAUDE.md, "What oil *grade* does P-104 use?", **declines**
  (coverage 0.48): `grade` is absent from the documents, which say "ISO VG 68". It is the same vocabulary mismatch as Q9, on a question
  outside the eval set, and it only works inside Q1 because the other words carry the coverage. Not fixed (no synonym list built from
  examples); the README now lists it under Limitations, and the examples use "What oil does P-104 use?", which answers.
  Lesson: a second, independent instance of the Q9 root cause is stronger evidence than the single question that first showed it.
- No behaviour change: 12/14, 0 unsafe, 86 tests.
- Not done: the stricter "cites every needed section" scoring is still deferred (entry 9); the README lists it under next steps.

### 11. Rank fusion (RRF), end to end  (Stretch, user's request)
- Tried: BM25 and dense rankings fused by RRF (`1/(60 + rank)` per list, k = 60 from the original paper, not tuned), with the
  gates **unchanged** (one variable). Same decision rule as entry 8, fixed before running.
- Prediction written before running, and how it held up:

  | Prediction | Measured | |
  |---|---|---|
  | Score ratios flatten towards 1 | median runner-up / top = **0.99** (BM25 0.76, linear hybrid 0.86, dense 0.92) | confirmed |
  | Evidence sets grow (every same-document chunk in the top 3 passes the 50% ratio) | Q2, Q8, Q12, Q13 gain one chunk each | confirmed |
  | Q5 / Q10 become unsafe because evidence grows | coverage unchanged (0.30, 0.36), still declined | **wrong**: the extra chunks don't hold the missing words |
  | Ambiguity gate fires more | Q7 offers 3 options instead of 2 (already a pass) | visible, no effect here |

- Result: official **7/8** (Q1 lost), extended 4/6, 0 unsafe, 3 missed (Q1, Q9, Q12). Retrieval alone: right section first 4/6 (same as
  BM25, below the linear hybrid's 5/6).
- Why Q1 fails: the same ranking cause as the linear hybrid (entry 8). The dense list ranks the Operating Envelope (which holds 80 C / 92 C)
  far below the incident chunks; fused, it leaves the top 3 and coverage drops 0.58 → 0.36.
- Decision, by the rule: **BM25 stays.** RRF is kept in the optional experiment (`RRFIndex`, tested against an independent computation of
  the formula). The flattened ratios confirm the design reason given in entry 8; if RRF were ever used here, the gates would need
  score-independent signals (rank gaps, or a reranker's score) instead of "≥ 80% of the top".
- Not tested: a reranker, a larger embedding model, other k values (tuning k on 14 questions would be fitting).

### 12. Cross-encoder reranker: best retrieval, still loses Q1, because of my own evidence rule  (Stretch, user's request)
- Why: entry 11 tested RRF *without* the reranker that normally follows it, so it did not test the full chain
  (`BM25 + dense → RRF → reranker → top 3`). The user pointed this out; my reply had presented the RRF verdict as if it closed the question.
- Tried: `Xenova/ms-marco-MiniLM-L-6-v2` (80 MB, Apache-2.0, chosen once before running), reranking the top 10 candidates.
  Two steps, one variable each: BM25 → reranker, then RRF → reranker. **Reorder only** ("option A"): hits keep their base scores, because
  cross-encoder scores are unbounded logits and the gates' ratios (0.5, 0.8) mean nothing on them. Same decision rule as entries 8 and 11.
- Prediction before running: better section ranking (Q2); Q9 and Q12 unchanged (the reranker doesn't change coverage); in step 2, Q1 might
  come back if its sections are in RRF's top 10.
- Result:

  | | file@1 | sec@1 | all needed sections in top 3 | official | unsafe |
  |---|---|---|---|---|---|
  | BM25 (baseline) | 6/6 | 4/6 | 5/6 | **8/8** | 0 |
  | BM25 → rerank | 5/6 | **5/6** | **6/6** | 7/8 (Q1 lost) | 0 |
  | RRF → rerank | 5/6 | **5/6** | **6/6** | 7/8 (Q1 lost) | 0 |

  The reranker gives the **best retrieval of every variant**, yet the system does worse. Q9 and Q12 unchanged, as predicted.
- Why Q1 fails (from the trace, not guessed): the reranker puts the incident's *Corrective Actions* first, by a hair (5.14 vs 4.68 and 4.60;
  it does mention ISO VG 68 oil and bearing temperature). **Both needed pump sections are in the top 3**, but gate 4 keeps as evidence only
  chunks from the **same document** as the top one, so they are dropped and coverage falls 0.58 → 0.25. Root cause: the **evidence rule**,
  not the reranker. The P-104 incident and the P-104 manual are about the same equipment; the rule doesn't know that.
- The broader finding, which also qualifies entries 8 and 11: **the gates were designed around BM25's behaviour** (its score ratios, which
  document comes first). Every comparison here therefore tests "does this retriever fit this decision layer?", not "which retriever is better".
  A retriever that ranks better can still lose end to end.
- Decision, by the rule: **BM25 stays.** Not changed, because it would be a second variable and it touches the core: build evidence from the
  same *equipment* (`subject`, already used for incidents) instead of the same *document*. It is the natural next experiment, to be measured
  against BM25 first, then with the reranker. Not tested: the reranker's score as the abstain signal (it would need calibration on labelled data).
