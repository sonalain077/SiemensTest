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
