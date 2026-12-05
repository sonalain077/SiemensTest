"""Retrieval tests: tokenizer rules, a BM25 score checked by hand, and edge cases."""
import math

import pytest

from assistant import config
from assistant.ingest import Chunk, load_corpus
from assistant.retrieve import BM25Index, stem, tokenize


def _chunk(i: int, text: str) -> Chunk:
    # Empty title and section on purpose: both are part of index_text, so a heading like "S1"
    # would add a token ("1") and change the chunk length in the hand computation below.
    return Chunk(f"t#{i}", "t.md", "", "", text, ())


# --- tokenizer --------------------------------------------------------------------------

def test_ids_stay_whole_and_case_insensitive():
    assert tokenize("Pump P-104 and inc-2026-041")[:2] == ["p-104", "inc-2026-041"]


def test_thousands_separator_and_decimals():
    toks = tokenize("Nominal speed 1,480 RPM at 4.5 mm/s")
    assert "1480" in toks and "4.5" in toks and "480" not in toks


def test_stopwords_and_single_letters_dropped():
    assert tokenize("What is the pump's alarm at 115 C?") == ["pump", "alarm", "115"]


@pytest.mark.parametrize("a,b", [("caused", "cause"), ("tripped", "trip"), ("bearings", "bearing"),
                                 ("limits", "limit"), ("temperatures", "temperature"),
                                 ("used", "uses")])
def test_stemming_joins_word_forms(a, b):
    assert stem(a) == stem(b)


def test_stemming_leaves_short_words_and_numbers():
    assert [stem(w) for w in ("gas", "rms", "glass", "92", "4.5")] == ["gas", "rms", "glass", "92", "4.5"]


# --- BM25 maths -------------------------------------------------------------------------

def test_bm25_score_matches_hand_computation():
    # A = "oil pump" (2 tokens), B = "seal seal pump" (3 tokens); N = 2, avgdl = 2.5
    index = BM25Index([_chunk(0, "oil pump"), _chunk(1, "seal seal pump")])
    k1, b = config.BM25_K1, config.BM25_B
    idf_seal = math.log((2 - 1 + 0.5) / (1 + 0.5) + 1)            # df = 1 -> ln 2
    norm_b = k1 * (1 - b + b * 3 / 2.5)
    expected = idf_seal * 2 * (k1 + 1) / (2 + norm_b)
    [hit] = index.search("seal")
    assert hit.chunk.chunk_id == "t#1"
    assert hit.score == pytest.approx(expected)


def test_length_normalisation_prefers_shorter_chunk_on_equal_tf():
    index = BM25Index([_chunk(0, "seal seal pump"), _chunk(1, "oil pump")])
    assert index.search("pump")[0].chunk.chunk_id == "t#1"


def test_idf_stays_positive_for_term_in_every_chunk():
    index = BM25Index([_chunk(i, "pump") for i in range(5)])
    assert index.idf["pump"] > 0


# --- edge cases: never crash, never return noise ------------------------------------------

@pytest.fixture(scope="module")
def corpus_index():
    return BM25Index(load_corpus(config.DOCS_DIR))


@pytest.mark.parametrize("query", ["", "   ", "what is the", "xyzzy plugh"])
def test_empty_stopword_and_zero_match_queries_return_nothing(corpus_index, query):
    assert corpus_index.search(query) == []


def test_k_bounds(corpus_index):
    assert corpus_index.search("pump", k=0) == []
    assert len(corpus_index.search("pump", k=999)) <= len(corpus_index.chunks)


def test_empty_corpus():
    assert BM25Index([]).search("pump") == []


def test_unknown_id_matches_nothing_by_itself(corpus_index):
    assert corpus_index.search("INC-2026-119") == []
