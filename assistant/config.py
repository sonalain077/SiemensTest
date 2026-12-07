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

# --- Retrieval ----------------------------------------------------------------------------

# BM25 parameters: the textbook defaults (Robertson & Zaragoza). With 13 chunks and 13
# questions there is no data to tune them on honestly, so we don't.
#   k1 = how fast repeated terms stop adding score (term-frequency saturation)
#   b  = how much a chunk is penalised for being longer than average (0 = never, 1 = fully)
BM25_K1 = 1.5
BM25_B = 0.75

# Light suffix stripping, so word forms match: caused/cause, tripped/trip, limits/limit.
# Measured in JOURNAL entry 3 (turning it off is the "before"). IDs and numbers are never stemmed.
USE_STEMMING = True

# Chunks passed on to the decision step. 3 is enough to see a runner-up from a different
# document (needed for the ambiguity check) without pulling in noise from a 13-chunk corpus.
TOP_K = 3

# --- Decision gates (answer / clarify / abstain) ---------------------------------------------
# Values set by reasoning before looking at results; a sensitivity sweep is reported in Phase 4.
# With 13 questions, tuning these to the eval set would only measure how well we fit it.

# Abstain if the evidence holds less than this share of the question's IDF-weighted content.
# 0.5 = "at least half of what the question asks about must actually be in the evidence."
MIN_COVERAGE = 0.5

# A second chunk from the SAME document joins the evidence if it scores at least this share of
# the top chunk. It lets an answer span sections (Q1 needs two) without pulling in weak matches.
SUPPORT_RATIO = 0.5

# Ask for clarification if a chunk about DIFFERENT equipment scores within 80% of the top
# chunk: BM25 can't tell the two apart, so picking one would be a guess.
AMBIGUITY_RATIO = 0.8

# Upper limit on quoted lines per chunk, so answers stay short even in "doc" chunk mode.
MAX_LINES_PER_CHUNK = 3

# Grammatical words only: they carry no topic. Deliberately generic (not chosen by looking at
# the eval questions). Content words like "used", "often", "latest" stay in, because whether
# the docs contain them is real evidence.
STOPWORDS = frozenset("""
a an the and or but if of to in on at by for from with without as into about over under
is are was were be been being am do does did doing done has have had having
what which who whom whose when where why how
this that these those there here it its they them their we our you your i me my
can could should would will shall may might must
any some all each other such no not only own same so than too very just
""".split())

# --- Dense / hybrid experiment (optional: requirements-dense.txt, assistant/dense.py) ---------
# The core assistant never uses these. They exist so run_dense_experiment.py can compare.

# Small English retrieval model (384-d, ~33M parameters, 65 MB, runs on CPU through ONNX). Chosen
# once, before running: comparing several models on 13 questions would be fitting the test set.
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_CACHE = ROOT / ".cache" / "fastembed"   # local, git-ignored, so the download happens once

# Hybrid score = ALPHA * BM25/max(BM25) + (1 - ALPHA) * min-max-scaled cosine. Equal weight,
# not tuned. Linear fusion rather than rank fusion (RRF): the gates compare score *sizes*
# ("nearly as strong as the top"), and RRF keeps only ranks. ALPHA = 1 reproduces BM25 exactly.
HYBRID_ALPHA = 0.5

# Reciprocal Rank Fusion: score = sum over retrievers of 1 / (RRF_K + rank). 60 is the value from the
# original paper (Cormack et al., 2009) and the usual default; not tuned. Tested end to end with the
# gates unchanged, to check the prediction that rank fusion flattens the score ratios they rely on.
RRF_K = 60

# Cross-encoder reranker: reads question and passage together. The standard small model (80 MB,
# Apache-2.0), chosen once before running. It reranks the top RERANK_CANDIDATES chunks of a base
# retriever. 10 of 13 chunks is nearly the whole corpus on purpose: this tests the reranker's
# ordering, not whether the base retriever found the candidates. ("Option A": it reorders only;
# the gates keep the base retriever's scores, because cross-encoder scores are unbounded logits.)
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 10

# A question word missing from the evidence counts as found if an evidence word has cosine >= this.
# Calibrated on generic word pairs, not on the eval questions (JOURNAL entry 8): synonyms 0.78-0.96,
# unrelated 0.57-0.68, antonyms 0.63-0.79. Antonyms are the danger ("alarm" vs "trip" limits),
# so the bar sits just above the highest antonym. Safety first: it loses a few true synonyms.
SEMANTIC_MATCH = 0.80
