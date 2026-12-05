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
