"""Decide whether to answer, ask for clarification, or abstain, using explicit, ordered gates.

The brief's hint: "abstention needs a rule, not hope". Every gate below is a rule that can be said
out loud, and each returns a human-readable reason, so every decision explains itself in the trace.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .ingest import Chunk, extract_entities
from .retrieve import BM25Index, Hit, tokenize

ANSWER, CLARIFY, ABSTAIN = "answer", "clarify", "abstain"


@dataclass(frozen=True)
class Decision:
    status: str                        # answer | clarify | abstain
    reason: str                        # why, in one sentence
    terms: tuple[str, ...] = ()        # question content terms (named IDs excluded)
    hits: tuple[Hit, ...] = ()         # candidates after the entity filter (for the trace)
    evidence: tuple[Hit, ...] = ()     # chunks quoted (answer) or offered as options (clarify)
    coverage: float | None = None
    missing: tuple[str, ...] = ()      # question words not found in the evidence


def subject(chunk: Chunk) -> tuple[str, ...]:
    """The equipment a chunk is about. An incident counts as its equipment (INC-2026-041 -> P-104),
    so "the P-104 notes" and "the P-104 incident" are not treated as two different subjects."""
    equipment = tuple(e for e in chunk.entities if not e.startswith("INC-"))
    return equipment or chunk.entities or (chunk.source,)


def _display_words(query: str) -> dict[str, str]:
    """Map each token back to the word the user typed, so reasons say 'changed', not 'chang'."""
    mapping: dict[str, str] = {}
    for word in re.findall(r"[\w'.-]+", query):
        for token in tokenize(word):
            mapping.setdefault(token, word.strip(".'").lower())
    return mapping


class Decider:
    def __init__(self, index: BM25Index, *, top_k: int = config.TOP_K,
                 min_coverage: float = config.MIN_COVERAGE,
                 support_ratio: float = config.SUPPORT_RATIO,
                 ambiguity_ratio: float = config.AMBIGUITY_RATIO) -> None:
        """Defaults come from config.py. They're arguments only so the eval can sweep them."""
        self.index = index
        self.top_k, self.min_coverage = top_k, min_coverage
        self.support_ratio, self.ambiguity_ratio = support_ratio, ambiguity_ratio
        # IDs mentioned anywhere in the corpus. Asking about anything else can't be answered.
        self.known_entities = {e for c in index.chunks for e in extract_entities(c.index_text)}
        self.id_subject = self._id_subjects(index.chunks, self.known_entities)

    @staticmethod
    def _id_subjects(chunks: list[Chunk], known: set[str]) -> dict[str, tuple[str, ...]]:
        """The equipment each ID stands for: itself, except an incident ID stands for its equipment.
        Needed so "INC-2026-041 on P-104" counts as one subject, not two."""
        subjects = {e: (e,) for e in known}
        for c in chunks:
            for e in c.entities:
                if e.startswith("INC-"):
                    subjects[e] = subject(c)
        return subjects

    # --- the gates, in order -------------------------------------------------------------

    def decide(self, query: str) -> Decision:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:                                                       # gate 1
            return Decision(ABSTAIN, "The question has no content words to search for.")

        named = extract_entities(query)
        unknown = [e for e in named if e not in self.known_entities]
        if unknown:                                                         # gate 2
            return Decision(ABSTAIN, f"No document mentions {', '.join(unknown)}.")

        content = tuple(t for t in terms if t.upper() not in named)
        equipment = {self.id_subject[e] for e in named}
        if len(equipment) > 1:                                              # gate 2b
            # Evidence is built from one document, so answering would silently cover only one of
            # them while reporting full coverage (JOURNAL entry 7). Asking is the safe, simple rule.
            return Decision(CLARIFY, f"The question names {len(equipment)} different pieces of "
                                     f"equipment ({', '.join(named)}). Please ask about one at a "
                                     f"time, so the answer isn't about only one of them.", content)
        hits = self.index.search(query, k=len(self.index.chunks))
        if named:                                                           # gate 3
            hits = [h for h in hits if set(h.chunk.entities) & set(named)]
        hits = tuple(hits[: self.top_k])
        if not hits:
            about = f" about {', '.join(named)}" if named else ""
            return Decision(ABSTAIN, f"No passage{about} matches the question.", content)
        if not content:
            return Decision(CLARIFY, f"The question names {', '.join(named)} but not what to look "
                                     f"up. What would you like to know?", content, hits)

        evidence = self._evidence(hits)                                     # gate 4
        cov, missing = self._coverage(content, evidence)
        shown = _display_words(query)
        missing_words = tuple(shown.get(t, t) for t in missing)
        if cov < self.min_coverage:                                       # gate 5
            return Decision(
                ABSTAIN,
                f"Evidence too weak: the best passages hold {cov:.0%} of the question's content "
                f"(need {self.min_coverage:.0%}). Not found: {', '.join(missing_words)}.",
                content, hits, evidence, cov, missing_words)

        if not named:                                                       # gate 6
            options = self._competing_subjects(hits)
            if len(options) > 1:
                return Decision(
                    CLARIFY,
                    f"The question fits {len(options)} different pieces of equipment about equally well.",
                    content, hits, options, cov, missing_words)

        return Decision(ANSWER, f"Evidence holds {cov:.0%} of the question's content.",  # gate 7
                        content, hits, evidence, cov, missing_words)

    # --- helpers -------------------------------------------------------------------------

    def _evidence(self, hits: tuple[Hit, ...]) -> tuple[Hit, ...]:
        """Top chunk plus strong runners-up from the same document (answers can span sections)."""
        top = hits[0]
        return tuple(h for h in hits if h is top or (
            h.chunk.source == top.chunk.source and h.score >= self.support_ratio * top.score))

    def _coverage(self, terms: tuple[str, ...], evidence) -> tuple[float, tuple[str, ...]]:
        """IDF-weighted share of the question's terms found in the evidence, plus the missing terms."""
        found = set().union(*(h.matched for h in evidence))
        total = sum(self.index.idf_of(t) for t in terms)
        got = sum(self.index.idf_of(t) for t in terms if t in found)
        return (got / total if total else 0.0), tuple(t for t in terms if t not in found)

    def _competing_subjects(self, hits: tuple[Hit, ...]) -> tuple[Hit, ...]:
        """Best chunk per distinct subject, kept if it scores nearly as high as the top chunk.

        Decided on retrieval strength alone ("BM25 can't tell these apart"). An earlier version also
        required each competitor to pass MIN_COVERAGE on its own, but that compared a single chunk
        against the top's multi-chunk evidence set, and the threshold sweep showed that raising
        MIN_COVERAGE then removed the clarification and made Q7 an unsafe answer (JOURNAL entry 5).
        """
        top = hits[0]
        options, seen = [top], {subject(top.chunk)}
        for h in hits[1:]:
            if subject(h.chunk) not in seen and h.score >= self.ambiguity_ratio * top.score:
                options.append(h)
                seen.add(subject(h.chunk))
        return tuple(options)
