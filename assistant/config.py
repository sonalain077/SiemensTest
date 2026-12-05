"""Every tunable constant in one place, each with the reason it was chosen.

Rule: no magic numbers anywhere else in the code. If a value changes, the JOURNAL records why
and what the eval numbers were before and after.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
EVAL_PATH = ROOT / "data" / "eval_questions.json"

# --- Ingest -------------------------------------------------------------------------------

# Plain-text formats only. The brief allows .pdf too, but every doc here is markdown, and
# skipping PDF avoids a parsing dependency and the extraction errors that come with it.
SUPPORTED_EXTENSIONS = (".md", ".txt")

# How documents are split into chunks:
#   "section": one chunk per markdown section (default). Sections are the author's own units of
#              meaning: "Lubrication & Seal Checks" is exactly the unit an operator would cite.
#   "doc":     whole document = one chunk. Experiment only (expected: dilutes relevance).
#   "bullet":  one chunk per list item. Experiment only (expected: loses context).
CHUNK_MODE = "section"

# Equipment and incident identifiers: P-104, C-202, CT-301, INC-2026-041.
# One pattern, reused for document metadata (now), whole-token IDs in retrieval (Phase 2)
# and the entity gates (Phase 3). The incident form is tried first so "INC-2026-041" is not
# partly matched as "INC-202".
ENTITY_PATTERN = r"\b(?:INC-\d{4}-\d{3}|[A-Z]{1,3}-\d{3})\b"
