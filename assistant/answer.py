"""Turn a Decision into text: quoted evidence with citations, a clarifying question, or an abstention.

Extractive by design: an answer is only ever lines copied from the documents, each followed by its
[file § section]. Nothing is generated, so a procedure can't be invented. Trade-off: no fluent
summary and no direct "yes/no" (Q3 quotes the line that says C-202 has no V-belts).
"""
from __future__ import annotations

import re

from . import config
from .decide import ABSTAIN, ANSWER, CLARIFY, Decision, subject
from .retrieve import BM25Index, Hit, tokenize

_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def _clean(line: str) -> str:
    return _LIST_MARKER_RE.sub("", line).strip()


def quote_lines(hit: Hit, terms: tuple[str, ...], index: BM25Index) -> list[str]:
    """The lines of a chunk worth quoting for this question.

    - If a question word appears in the section HEADING, the whole section answers it
      ("caused" -> "Root Cause & Contributing Factors"): quote the section.
    - Otherwise quote the lines that contain question words, ranked by IDF weight.
    Words from the document title (e.g. "pump") are ignored for line choice: every line of the
    document is "about the pump", so they don't help pick a line.
    """
    lines = [l for l in hit.chunk.text.splitlines() if l.strip()]
    title_terms = set(tokenize(hit.chunk.doc_title))
    useful = {t for t in terms if t not in title_terms}

    if useful & set(tokenize(hit.chunk.section)):
        chosen = lines[: config.MAX_LINES_PER_CHUNK]
    else:
        scored = [(sum(index.idf_of(t) for t in useful & set(tokenize(l))), i)
                  for i, l in enumerate(lines)]
        best = sorted((s for s in scored if s[0] > 0), reverse=True)[: config.MAX_LINES_PER_CHUNK]
        chosen = [lines[i] for i in sorted(i for _, i in best)] or lines[: config.MAX_LINES_PER_CHUNK]
    return [_clean(l) for l in chosen]


def render(decision: Decision, index: BM25Index) -> str:
    if decision.status == ANSWER:
        out = [f"ANSWER ({decision.reason})"]
        for hit in decision.evidence:
            out += [f"  - {line}  [{hit.chunk.citation}]"
                    for line in quote_lines(hit, decision.terms, index)]
        return "\n".join(out)

    if decision.status == CLARIFY:
        out = [f"CLARIFY: {decision.reason}"]
        if decision.evidence:
            out.append("  Which one do you mean?")
            out += [f"  - {', '.join(subject(h.chunk))}: {h.chunk.doc_title}  [{h.chunk.citation}]"
                    for h in decision.evidence]
        return "\n".join(out)

    assert decision.status == ABSTAIN
    return f"ABSTAIN: I can't answer this from the documents.\n  Reason: {decision.reason}"
