"""Dense experiment tests: the comparison is fair (one variable at a time) and stays traceable.

Skipped unless the optional dependency and the model are present, so the core suite never needs
a download (pip install -r requirements-dense.txt; python run_dense_experiment.py).
"""
import pytest

pytest.importorskip("fastembed")

from assistant import config  # noqa: E402
from assistant.decide import Decider  # noqa: E402
from assistant.evaluate import load_questions  # noqa: E402
from assistant.ingest import load_corpus  # noqa: E402
from assistant.retrieve import BM25Index  # noqa: E402

if not config.DENSE_CACHE.exists():
    pytest.skip("embedding model not downloaded yet", allow_module_level=True)

from assistant.dense import Embedder, HybridIndex, SemanticDecider  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    chunks = load_corpus()
    return chunks, Embedder()


def _summary(d):
    return d.status, round(d.coverage or 0, 6), [h.chunk.citation for h in d.evidence]


def test_embeddings_are_deterministic(setup):
    _, embedder = setup
    a = embedder.model.embed(["Replace mechanical seal cartridge every 18 months"])
    b = embedder.model.embed(["Replace mechanical seal cartridge every 18 months"])
    assert (next(iter(a)) == next(iter(b))).all()


def test_hybrid_with_alpha_1_is_exactly_bm25(setup):
    """The hybrid index changes only the retriever: at alpha=1 every decision equals the baseline."""
    chunks, embedder = setup
    base, hybrid = Decider(BM25Index(chunks)), Decider(HybridIndex(chunks, embedder, alpha=1.0))
    for q in load_questions():
        assert _summary(hybrid.decide(q["question"])) == _summary(base.decide(q["question"])), q["id"]


def test_semantic_decider_with_impossible_bar_is_exactly_lexical(setup):
    """SemanticDecider changes only gate 5: with a bar no cosine can reach, nothing changes."""
    chunks, embedder = setup
    index = BM25Index(chunks)
    base, semantic = Decider(index), SemanticDecider(index, embedder, match=1.01)
    for q in load_questions():
        assert _summary(semantic.decide(q["question"])) == _summary(base.decide(q["question"])), q["id"]


def test_accepted_near_synonym_is_named_in_the_reason(setup):
    chunks, embedder = setup
    d = SemanticDecider(BM25Index(chunks), embedder, match=0.75).decide(
        "How often should the P-104 seal be changed?")
    assert "changed≈replace" in d.reason


def test_rrf_score_is_the_sum_of_reciprocal_ranks(setup):
    """Checked against an independent computation of the formula, for every chunk of one query."""
    from assistant.dense import RRFIndex
    chunks, embedder = setup
    index = RRFIndex(chunks, embedder)
    query = "What oil does P-104 use?"
    bm25_rank = {h.chunk.chunk_id: r for r, h in enumerate(BM25Index(chunks).search(query, k=len(chunks)), 1)}
    cos = index.cosines(query)
    dense_rank = {chunks[i].chunk_id: r for r, i in enumerate(sorted(range(len(chunks)), key=lambda i: -cos[i]), 1)}
    for h in index.search(query, k=len(chunks)):
        expected = 1 / (config.RRF_K + dense_rank[h.chunk.chunk_id])
        if h.chunk.chunk_id in bm25_rank:
            expected += 1 / (config.RRF_K + bm25_rank[h.chunk.chunk_id])
        assert h.score == pytest.approx(expected)


def test_reranker_only_reorders_the_base_candidates(setup):
    """Option A: same candidates, same base scores, only the order changes (JOURNAL entry 12)."""
    from assistant.dense import RerankIndex
    chunks, _ = setup
    base = BM25Index(chunks)
    reranked = RerankIndex(base)
    query = "What oil grade is used for Pump P-104 bearing lubrication?"
    before = {h.chunk.chunk_id: h.score for h in base.search(query, k=config.RERANK_CANDIDATES)}
    after = {h.chunk.chunk_id: h.score for h in reranked.search(query, k=config.RERANK_CANDIDATES)}
    assert before == after
