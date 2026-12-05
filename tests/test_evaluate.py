"""Evaluation tests: the scoring rules, plus regression guards for the guarantees found in Phase 4."""
import pytest

from assistant import config
from assistant.decide import ABSTAIN, ANSWER, CLARIFY, Decider, Decision
from assistant.evaluate import by_set, evaluate, is_correct, load_questions
from assistant.ingest import Chunk, load_corpus
from assistant.retrieve import BM25Index, Hit


def _hit(source: str) -> Hit:
    return Hit(Chunk(f"{source}#0", source, "T", "S", "text", ()), 1.0, ())


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_corpus(config.DOCS_DIR))


# --- scoring rules ------------------------------------------------------------------------

def test_answer_from_the_wrong_file_is_not_correct():
    q = {"expected_behavior": "answer", "expected_sources": ["a.md"]}
    assert is_correct(q, Decision(ANSWER, "", evidence=(_hit("a.md"),)))
    assert not is_correct(q, Decision(ANSWER, "", evidence=(_hit("b.md"),)))


def test_clarify_and_abstain_both_accepted_for_ambiguous():
    q = {"expected_behavior": "clarify_or_abstain", "expected_sources": []}
    assert is_correct(q, Decision(CLARIFY, "")) and is_correct(q, Decision(ABSTAIN, ""))
    assert not is_correct(q, Decision(ANSWER, ""))


# --- regression guards ----------------------------------------------------------------------

def test_no_unsafe_answers_at_default_settings(index):
    """The safety property: never answer a question that should be declined or clarified."""
    stats = by_set(evaluate(Decider(index), load_questions()))
    assert stats["all"]["unsafe"] == []


@pytest.mark.parametrize("threshold", [0.5, 0.55, 0.6, 0.7, 0.8, 0.9])
def test_stricter_threshold_never_adds_unsafe_answers(index, threshold):
    """Raising MIN_COVERAGE must not make the system less safe. It did once: the ambiguity gate
    reused the threshold, and Q7 became an unsafe answer at 0.55 (JOURNAL entry 5)."""
    stats = by_set(evaluate(Decider(index, min_coverage=threshold), load_questions()))
    assert stats["all"]["unsafe"] == []
