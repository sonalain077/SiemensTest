"""Shared evaluation logic: run the eval set through the full pipeline and score it.

One definition of "correct", used by both `ask.py --all` and `run_eval.py`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config
from .decide import ABSTAIN, ANSWER, CLARIFY, Decider, Decision

# Behaviour each expected outcome accepts.
ACCEPTED = {"answer": {ANSWER}, "abstain": {ABSTAIN}, "clarify_or_abstain": {CLARIFY, ABSTAIN}}
TYPES = ("answerable", "unanswerable", "ambiguous")


@dataclass(frozen=True)
class Row:
    q: dict
    decision: Decision
    ok: bool
    retrieval: dict[str, bool] | None  # answerable questions only


def load_questions(path: Path = config.EVAL_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_correct(q: dict, d: Decision) -> bool:
    """Right behaviour, and when answering, at least one cited chunk comes from an expected file.
    (File level rather than section level so the 'doc' chunking experiment is judged fairly.)"""
    if d.status not in ACCEPTED[q["expected_behavior"]]:
        return False
    if d.status == ANSWER:
        return any(h.chunk.source in q["expected_sources"] for h in d.evidence)
    return True


def retrieval_hits(q: dict, d: Decision, k: int = config.TOP_K) -> dict[str, bool]:
    """Hit@k on the candidates the pipeline actually used (BM25 ranking after the entity filter).

    file@k  = an expected FILE in the top-k   (the brief's Hit@k)
    sec@k   = an expected SECTION in the top-k (stricter: file@1 was 6/6 while sections were wrong)
    all_secs@k = every section the answer needs is in the top-k (multi-section answers)
    """
    files = [h.chunk.source for h in d.hits]
    cites = [h.chunk.citation for h in d.hits]
    want_files, want_secs = q["expected_sources"], q.get("expected_sections", [])
    return {
        "file@1": any(f in want_files for f in files[:1]),
        f"file@{k}": any(f in want_files for f in files[:k]),
        "sec@1": any(c in want_secs for c in cites[:1]),
        f"sec@{k}": any(c in want_secs for c in cites[:k]),
        f"all_secs@{k}": bool(want_secs) and all(s in cites[:k] for s in want_secs),
    }


def evaluate(decider: Decider, questions: list[dict]) -> list[Row]:
    rows = []
    for q in questions:
        d = decider.decide(q["question"])
        hits = retrieval_hits(q, d) if q["type"] == "answerable" else None
        rows.append(Row(q, d, is_correct(q, d), hits))
    return rows


def summarize(rows: list[Row]) -> dict:
    """Behaviour + safety + retrieval numbers for one group of rows."""
    should_not_answer = [r for r in rows if r.q["expected_behavior"] != "answer"]
    did_not_answer = [r for r in rows if r.decision.status != ANSWER]
    true_pos = [r for r in did_not_answer if r.q["expected_behavior"] != "answer"]
    answerable = [r for r in rows if r.retrieval is not None]
    return {
        "n": len(rows),
        "correct": sum(r.ok for r in rows),
        "by_type": {t: (sum(r.ok for r in rows if r.q["type"] == t),
                        sum(r.q["type"] == t for r in rows)) for t in TYPES},
        # The safety number: answered although the right move was to abstain or clarify.
        "unsafe": [r.q["id"] for r in rows if r.decision.status == ANSWER
                   and r.q["expected_behavior"] != "answer"],
        # The cost of caution: should have answered, didn't (or cited the wrong file).
        "missed": [r.q["id"] for r in rows if r.q["expected_behavior"] == "answer" and not r.ok],
        "abstain_precision": (len(true_pos), len(did_not_answer)),
        "abstain_recall": (len(true_pos), len(should_not_answer)),
        "retrieval": {m: (sum(r.retrieval[m] for r in answerable), len(answerable))
                      for m in (answerable[0].retrieval if answerable else {})},
    }


def by_set(rows: list[Row]) -> dict[str, dict]:
    groups = {"official": [r for r in rows if r.q["set"] == "official"],
              "extended": [r for r in rows if r.q["set"] == "extended"],
              "all": rows}
    return {name: summarize(g) for name, g in groups.items() if g}
