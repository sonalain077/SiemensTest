"""Optional semantic-search experiments. Not used by the core assistant.

Needs `pip install fastembed` and a one-time download of two small models (about 150 MB). Each class
changes one thing, so each effect can be measured on its own:

- HybridIndex: which chunks are retrieved. The score mixes BM25 with embedding cosine.
- RRFIndex: the same two rankings, fused by rank instead of score.
- RerankIndex: a cross-encoder rereads the top candidates and reorders them.
- SemanticDecider: whether the evidence is judged sufficient. The coverage check also accepts a
  near-synonym ("changed" ~ "replace") when the exact word is missing.

SemanticDecider exists because for Q9 the right chunk was already retrieved and the keyword
coverage check rejected it. A better retriever alone can't fix that.
"""
from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from . import config
from .decide import Decider, Decision, _display_words
from .ingest import Chunk
from .retrieve import BM25Index, Hit, tokenize

_WORD_RE = re.compile(r"[a-z]+")


class Embedder:
    """Wraps the embedding model and caches vectors, so each text is embedded once per run."""

    def __init__(self, model: str = config.DENSE_MODEL) -> None:
        from fastembed import TextEmbedding  # imported here: the core never needs it
        self.model = TextEmbedding(model, cache_dir=str(config.DENSE_CACHE))
        self._cache: dict[str, np.ndarray] = {}

    def vectors(self, texts: list[str]) -> np.ndarray:
        """Unit-length vectors (the model normalises them), so a dot product is the cosine."""
        new = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for text, vec in zip(new, self.model.embed(new)):
            self._cache[text] = np.asarray(vec, dtype=np.float64)
        return np.array([self._cache[t] for t in texts]) if texts else np.zeros((0, 0))


class HybridIndex(BM25Index):
    """BM25 plus embedding cosine. alpha=1 is plain BM25, alpha=0 is dense only.

    Both parts are scaled per query so the top chunk is 1, which keeps BM25's score *ratios*
    intact (dividing by the max doesn't change them). That's why alpha=1 reproduces BM25
    exactly, including the ratio-based gates; a test checks it.
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder,
                 alpha: float = config.HYBRID_ALPHA) -> None:
        super().__init__(chunks)
        self.embedder, self.alpha = embedder, alpha
        self.chunk_vectors = embedder.vectors([c.index_text for c in self.chunks])

    def cosines(self, query: str) -> np.ndarray:
        return self.chunk_vectors @ self.embedder.vectors([query])[0]

    def search(self, query: str, k: int = config.TOP_K) -> list[Hit]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not self.chunks or k <= 0:
            return []  # same contract as BM25: a question with no content words finds nothing

        bm25 = {id(h.chunk): h for h in super().search(query, k=len(self.chunks))}
        top_bm25 = max((h.score for h in bm25.values()), default=0.0)
        cos = self.cosines(query)
        spread = float(cos.max() - cos.min())
        cos_scaled = (cos - cos.min()) / spread if spread > 0 else np.ones_like(cos)

        hits = []
        for chunk, c, tf in zip(self.chunks, cos_scaled, self.tfs):
            lexical = bm25[id(chunk)].score / top_bm25 if id(chunk) in bm25 else 0.0
            score = self.alpha * lexical + (1 - self.alpha) * float(c)
            if score > 0:
                hits.append(Hit(chunk, score, tuple(t for t in terms if t in tf)))
        hits.sort(key=lambda h: h.score, reverse=True)  # stable: ties keep corpus order
        return hits[:k]



class RRFIndex(HybridIndex):
    """BM25 and dense rankings fused by Reciprocal Rank Fusion: only ranks count, not score sizes.

    BM25 ranks only chunks sharing a word with the question; dense ranks every chunk. A chunk gets
    1 / (RRF_K + rank) from each list it is in. The gates are left unchanged on purpose (one variable).
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder, k: int = config.RRF_K) -> None:
        super().__init__(chunks, embedder, alpha=1.0)
        self.k = k

    def search(self, query: str, k: int = config.TOP_K) -> list[Hit]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not self.chunks or k <= 0:
            return []
        lexical = BM25Index.search(self, query, k=len(self.chunks))
        cos = self.cosines(query)
        dense = sorted(range(len(self.chunks)), key=lambda i: -cos[i])   # stable: ties keep corpus order

        score = [0.0] * len(self.chunks)
        position = {id(c): i for i, c in enumerate(self.chunks)}
        for rank, h in enumerate(lexical, 1):
            score[position[id(h.chunk)]] += 1 / (self.k + rank)
        for rank, i in enumerate(dense, 1):
            score[i] += 1 / (self.k + rank)

        hits = [Hit(c, s, tuple(t for t in terms if t in tf))
                for c, s, tf in zip(self.chunks, score, self.tfs)]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


class RerankIndex:
    """A base retriever whose top candidates are reordered by a cross-encoder.

    Reorders only ("option A"): each hit keeps its base score, so the gates still compare the base
    retriever's score sizes. Cross-encoder scores are unbounded logits (often negative), and the gates'
    ratios (0.5, 0.8) mean nothing on them. Everything except search() is the base index's.
    """

    def __init__(self, base: BM25Index, model: str = config.RERANK_MODEL,
                 candidates: int = config.RERANK_CANDIDATES) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # optional dependency
        self.base, self.candidates = base, candidates
        self.model = TextCrossEncoder(model, cache_dir=str(config.DENSE_CACHE))

    def __getattr__(self, name: str):
        return getattr(self.base, name)   # chunks, idf_of, tfs: unchanged from the base retriever

    def rerank_scores(self, query: str, hits: list[Hit]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, [h.chunk.index_text for h in hits])]

    def search(self, query: str, k: int = config.TOP_K) -> list[Hit]:
        hits = self.base.search(query, k=len(self.base.chunks))
        if not hits or k <= 0:
            return []
        head, tail = hits[: self.candidates], hits[self.candidates:]
        scores = self.rerank_scores(query, head)
        order = sorted(range(len(head)), key=lambda i: -scores[i])   # stable: ties keep base order
        return ([head[i] for i in order] + tail)[:k]

class SemanticDecider(Decider):
    """Same gates, but coverage also accepts near-synonyms found in the evidence.

    Each soft match is written into the reason ("changed≈replaced 0.83"), so a semantic decision
    stays as traceable as a lexical one.
    """

    def __init__(self, index: BM25Index, embedder: Embedder, *,
                 match: float = config.SEMANTIC_MATCH, **kwargs) -> None:
        super().__init__(index, **kwargs)
        self.embedder, self.match = embedder, match
        self._shown: dict[str, str] = {}
        self._soft: dict[str, tuple[str, float]] = {}

    def decide(self, query: str) -> Decision:
        self._shown, self._soft = _display_words(query), {}
        d = super().decide(query)
        if not self._soft:
            return d
        pairs = ", ".join(f"{self._shown.get(t, t)}≈{w} {s:.2f}" for t, (w, s) in self._soft.items())
        return replace(d, reason=f"{d.reason} Near-synonyms accepted: {pairs}.")

    def _coverage(self, terms, evidence) -> tuple[float, tuple[str, ...]]:
        found = set().union(*(h.matched for h in evidence))
        words = sorted({w for h in evidence for w in _WORD_RE.findall(h.chunk.index_text.lower())
                        if len(w) > 1 and w not in config.STOPWORDS})
        if words:
            vocab = self.embedder.vectors(words)
            for t in terms:
                if t in found:
                    continue
                sims = vocab @ self.embedder.vectors([self._shown.get(t, t)])[0]
                best = int(np.argmax(sims))
                if sims[best] >= self.match:
                    self._soft[t] = (words[best], float(sims[best]))
                    found.add(t)
        total = sum(self.index.idf_of(t) for t in terms)
        got = sum(self.index.idf_of(t) for t in terms if t in found)
        return (got / total if total else 0.0), tuple(t for t in terms if t not in found)
