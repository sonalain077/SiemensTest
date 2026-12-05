"""Decision-gate tests: each gate fires for the right reason, and answers never leave the documents."""
import json

import pytest

from assistant import config
from assistant.answer import quote_lines, render
from assistant.decide import ABSTAIN, ANSWER, CLARIFY, Decider, subject
from assistant.ingest import load_corpus
from assistant.retrieve import BM25Index


@pytest.fixture(scope="module")
def setup():
    index = BM25Index(load_corpus(config.DOCS_DIR))
    return index, Decider(index)


# --- one test per gate ------------------------------------------------------------------

@pytest.mark.parametrize("query", ["", "   ", "what is the", "?!"])
def test_gate1_no_content_words_abstains(setup, query):
    assert setup[1].decide(query).status == ABSTAIN


def test_gate2_unknown_id_abstains_even_though_words_match(setup):
    d = setup[1].decide("What was the root cause of incident INC-2026-119?")
    assert d.status == ABSTAIN and "INC-2026-119" in d.reason


def test_gate3_entity_filter_never_cites_other_equipment(setup):
    d = setup[1].decide("What is the bearing temperature trip limit for Compressor C-202?")
    assert d.status == ABSTAIN
    assert all("C-202" in h.chunk.entities for h in d.hits)  # pump docs were filtered out


def test_bare_id_asks_what_to_look_up(setup):
    assert setup[1].decide("P-104").status == CLARIFY


def test_zero_match_abstains(setup):
    assert setup[1].decide("xyzzy plugh").status == ABSTAIN


def test_gate5_weak_coverage_abstains_and_names_missing_words(setup):
    d = setup[1].decide("What vendor part number is used for the Compressor C-202 anti-surge valve actuator?")
    assert d.status == ABSTAIN and d.coverage < config.MIN_COVERAGE
    assert {"vendor", "actuator"} <= set(d.missing)


def test_gate6_ambiguity_offers_distinct_subjects(setup):
    d = setup[1].decide("What is the pump's alarm threshold?")
    assert d.status == CLARIFY
    assert {subject(h.chunk) for h in d.evidence} == {("P-104",), ("P-105",)}


def test_named_entity_skips_ambiguity(setup):
    d = setup[1].decide("What is the P-105 alarm threshold?")
    assert d.status == ANSWER
    assert {h.chunk.source for h in d.evidence} == {"pump_p105_maintenance.md"}


def test_answer_can_span_two_sections_of_one_document(setup):
    d = setup[1].decide("What caused the March 14, 2026 trip on Pump P-104?")
    assert d.status == ANSWER
    assert any(h.chunk.section.startswith("Root Cause") for h in d.evidence)


def test_incident_counts_as_its_equipment(setup):
    incident = next(c for c in setup[0].chunks if c.source.startswith("incident_inc_2026_041"))
    assert subject(incident) == ("P-104",)


# --- grounding: the property that matters most --------------------------------------------

def test_every_quoted_line_is_verbatim_from_its_chunk(setup):
    index, decider = setup
    questions = json.loads(config.EVAL_PATH.read_text(encoding="utf-8"))
    for q in questions:
        d = decider.decide(q["question"])
        for hit in d.evidence if d.status == ANSWER else ():
            for line in quote_lines(hit, d.terms, index):
                assert line in hit.chunk.text, (q["id"], line)


def test_render_handles_every_status(setup):
    index, decider = setup
    for query in ["", "P-104", "xyzzy", "What is the pump's alarm threshold?", "What oil does P-104 use?"]:
        assert render(decider.decide(query), index)


def test_empty_corpus_abstains():
    assert Decider(BM25Index([])).decide("pump temperature").status == ABSTAIN
