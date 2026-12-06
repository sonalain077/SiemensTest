"""Edge cases (PLAN Phase 6): bad input gives a clean result, never an exception.

The plan's checklist, and where each item is tested:
  empty file, whitespace-only file ... test_ingest.py::test_empty_and_whitespace_files_are_skipped_not_crashing
  file without headings .............. test_ingest.py::test_file_without_headings_falls_back_to_paragraphs
  missing corpus folder .............. test_ingest.py::test_missing_folder_returns_empty_corpus
  empty corpus ....................... test_decide.py::test_empty_corpus_abstains
  empty / stopword-only question ..... test_decide.py::test_gate1_no_content_words_abstains
  nonsense question ("xyzzy") ........ test_decide.py::test_zero_match_abstains
  k larger than the chunk count ...... test_retrieve.py::test_k_bounds
This file adds what the checklist missed: an existing but empty folder, undecodable bytes, non-text files,
a corpus made only of the odd fixtures, odd questions through the whole pipeline, and the command line itself.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from assistant import config
from assistant.answer import render
from assistant.decide import ABSTAIN, ANSWER, CLARIFY, Decider
from assistant.ingest import load_corpus
from assistant.retrieve import BM25Index

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def setup():
    index = BM25Index(load_corpus(config.DOCS_DIR))
    return index, Decider(index)


# --- odd corpora ------------------------------------------------------------------------------

def test_existing_but_empty_folder_gives_empty_corpus_and_abstains(tmp_path):
    chunks = load_corpus(tmp_path)
    assert chunks == []
    assert Decider(BM25Index(chunks)).decide("pump temperature").status == ABSTAIN


def test_undecodable_bytes_are_replaced_not_raised(tmp_path):
    (tmp_path / "bad.md").write_bytes(b"# Pump Z-100\n\n## Notes\nLimit \xff\xfe 70 C\n")
    [chunk] = load_corpus(tmp_path)
    assert chunk.entities == ("Z-100",) and "70 C" in chunk.text


def test_non_text_files_are_ignored(tmp_path):
    (tmp_path / "manual.pdf").write_bytes(b"%PDF-1.4 \x00\x01")
    (tmp_path / "notes.docx").write_bytes(b"PK\x03\x04")
    assert load_corpus(tmp_path) == []


def test_corpus_of_only_odd_files_still_answers_with_a_citation():
    """Fixtures only: the empty and whitespace files are skipped, the heading-less file still works end to end."""
    index = BM25Index(load_corpus(FIXTURES))
    d = Decider(index).decide("What if the CT-301 gearbox oil temperature exceeds 85 C?")
    assert d.status == ANSWER
    assert "[no_headings.txt § Paragraph 2]" in render(d, index)


# --- odd questions, whole pipeline ------------------------------------------------------------

ODD_QUESTIONS = [
    "", "   ", "?!", "\x00\x01", "the of and", "xyzzy", "P-999", "p-104", "P-104?", "INC-2026-041",
    "Compare P-104 and P-999", "温度 ポンプ", "<script>alert(1)</script>", "C-202'; DROP TABLE docs;--",
    "pump " * 5000,
]


@pytest.mark.parametrize("query", ODD_QUESTIONS, ids=lambda q: repr(q[:24]))
def test_odd_questions_never_raise(setup, query):
    index, decider = setup
    d = decider.decide(query)
    assert d.status in {ANSWER, CLARIFY, ABSTAIN} and d.reason
    assert render(d, index).strip()


def test_one_unknown_id_among_known_ones_still_abstains(setup):
    d = setup[1].decide("Compare P-104 and P-999")
    assert d.status == ABSTAIN and "P-999" in d.reason


# --- the user-facing boundary -----------------------------------------------------------------

@pytest.mark.parametrize("arg", ["", "   "])
def test_command_line_handles_an_empty_question(arg):
    result = subprocess.run([sys.executable, "ask.py", arg], cwd=config.ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "ABSTAIN" in result.stdout


# --- two named equipment IDs (JOURNAL entries 7 and 9) --------------------------------------------

def test_two_pieces_of_equipment_are_never_answered_about_only_one(setup):
    """Found in Phase 6 as a half-answer reporting 100%; fixed by gate 2b (ask one at a time)."""
    d = setup[1].decide("What are the alarm thresholds of P-104 and P-105?")
    assert d.status == CLARIFY and "P-104" in d.reason and "P-105" in d.reason


@pytest.mark.parametrize("query", [
    "What caused INC-2026-041 on P-104?",            # an incident and its own equipment: one subject
    "What caused INC-2026-041?",                      # a single ID
    "What is the alarm threshold of P-104 and P-104?",  # the same ID twice
])
def test_one_subject_is_not_mistaken_for_two(setup, query):
    assert setup[1].decide(query).status == ANSWER


def test_incident_of_another_equipment_counts_as_a_second_subject(setup):
    """P-104 with INC-2026-088 (a C-202 incident) really is two pieces of equipment."""
    assert setup[1].decide("Compare P-104 and INC-2026-088").status == CLARIFY
