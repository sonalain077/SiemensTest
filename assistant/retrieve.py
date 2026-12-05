"""Tokenizer + BM25 retrieval over chunks.

Hand-written (about 40 lines) rather than imported, so every score can be traced back to the formula:

    score(q, d) = sum over query terms t found in d of
                  IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    IDF(t) = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )

The "+ 1" inside the log (the Lucene variant) keeps IDF positive. Classic Robertson IDF goes
negative for a term in more than half the chunks, so matching a common word would *lower* a
chunk's score. In a 13-chunk corpus "temperature" or "pump" easily cross that line.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from . import config
from .ingest import Chunk, load_corpus

_ENTITY_RE = re.compile(config.ENTITY_PATTERN, re.IGNORECASE)
_WORD_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")


def stem(word: str) -> str:
    """Minimal suffix stripper: 4 rules you can say out loud, instead of a full Porter stemmer.

    1. plural:          bearings -> bearing, temperatures -> temperatur(e)
    2. verb endings:    caused -> caus, bearing -> bear, tripped -> tripp, used -> use
    3. trailing e:      cause -> caus, temperature -> temperatur   (so 1-2 and 3 meet)
    4. double final:    tripp -> trip                               (not l/s/z: "glass", "fill")
    A suffix is only removed if at least 3 letters remain, so short words ("gas", "rms") survive.
    """
    if word.isdigit() or not word.isalpha():
        return word
    for suffixes in (("es", "s"), ("ing", "ed")):
        for suf in suffixes:
            if word.endswith(suf) and not word.endswith("ss") and len(word) - len(suf) >= 3:
                word = word[: -len(suf)]
                break
    if word.endswith("ed") and len(word) == 4:  # "used" -> "use": too short for rule 2, keep its e
        word = word[:-1]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercased content tokens, with equipment/incident IDs kept whole.

    Why IDs first: a plain word split turns "P-104" into "p" + "104". "104" is then a weak,
    ambiguous number, and "INC-2026-041" would spray "2026" into every incident. Pulling IDs
    out first makes "p-104" one rare, highly specific token, which is how an operator thinks of it.
    """
    text = _THOUSANDS_RE.sub("", text)  # "1,480 RPM" -> "1480", not "1" + "480"
    ids = [m.lower() for m in _ENTITY_RE.findall(text)]
    rest = _ENTITY_RE.sub(" ", text).lower()
    # Single letters are split-off fragments, not words: "pump's" -> "s", "115 C" -> "c",
    # "V-belts" -> "v". Left in, "s" matched "mm/s" (Q11). Digits are kept: "5" can matter.
    words = [w for w in _WORD_RE.findall(rest)
             if w not in config.STOPWORDS and (len(w) > 1 or w.isdigit())]
    if config.USE_STEMMING:
        words = [stem(w) for w in words]
    return ids + words


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    matched: tuple[str, ...]  # query terms found in this chunk (used later for coverage)


class BM25Index:
    def __init__(self, chunks: list[Chunk],
                 k1: float = config.BM25_K1, b: float = config.BM25_B) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(c.index_text)) for c in self.chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.chunks else 0.0
        n = len(self.chunks)
        df = Counter(term for tf in self.tfs for term in tf)
        self.idf = {t: math.log((n - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    def idf_of(self, term: str) -> float:
        """IDF of any term. A term found in no chunk gets the maximum (df = 0).

        Used by the coverage check: a question word the corpus never mentions is as specific as
        a word can be, so its absence counts heavily against answering.
        """
        n = len(self.chunks)
        return self.idf.get(term, math.log((n + 0.5) / 0.5 + 1))

    def search(self, query: str, k: int = config.TOP_K) -> list[Hit]:
        """Top-k chunks by BM25. Chunks sharing no query term are never returned."""
        terms = list(dict.fromkeys(tokenize(query)))  # each query term counts once
        if not terms or not self.chunks or k <= 0:
            return []

        hits = []
        for chunk, tf, length in zip(self.chunks, self.tfs, self.lengths):
            matched = tuple(t for t in terms if t in tf)
            if not matched:
                continue
            norm = self.k1 * (1 - self.b + self.b * length / self.avgdl)
            score = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in matched)
            hits.append(Hit(chunk, score, matched))

        hits.sort(key=lambda h: h.score, reverse=True)  # stable sort: ties keep corpus order
        return hits[:k]


# --- CLI ------------------------------------------------------------------------------------

def _print_hits(hits: list[Hit]) -> None:
    if not hits:
        print("    (no chunk shares a term with the query)")
    for rank, h in enumerate(hits, 1):
        print(f"    {rank}. {h.score:5.2f}  {h.chunk.citation:<62} matched={list(h.matched)}")


def _check(index: BM25Index, k: int) -> None:
    """Search-only pass over the eval set: top-k per question + Hit@1 / Hit@k for answerable ones."""
    questions = json.loads(config.EVAL_PATH.read_text(encoding="utf-8"))
    rows: dict[str, list[dict[str, bool]]] = {}
    for q in questions:
        hits = index.search(q["question"], k)
        print(f"\n{q['id']} [{q['type']}] {q['question']}")
        print(f"    query tokens: {tokenize(q['question'])}   expected: {q['expected_sections'] if 'expected_sections' in q else q['expected_sources'] or '-'}")
        _print_hits(hits)
        if q["type"] == "answerable":
            files = [h.chunk.source for h in hits]
            cites = [h.chunk.citation for h in hits]
            want_files, want_secs = q["expected_sources"], q["expected_sections"]
            rows.setdefault(q["set"], []).append({
                "file@1": any(f in want_files for f in files[:1]),
                f"file@{k}": any(f in want_files for f in files),
                "sec@1": any(c in want_secs for c in cites[:1]),
                f"sec@{k}": any(c in want_secs for c in cites),
                f"all_secs@{k}": all(s in cites for s in want_secs),
            })

    print("\nRetrieval only, answerable questions:")
    print("  file@k = an expected FILE in the top-k (the brief's Hit@k)")
    print("  sec@k  = an expected SECTION in the top-k (stricter)")
    print(f"  all_secs@{k} = every section the answer needs is in the top-{k}")
    for name, per in rows.items():
        cells = "   ".join(f"{m} = {sum(r[m] for r in per)}/{len(per)}" for m in per[0])
        print(f"    {name:<9} {cells}")


def _main() -> None:
    parser = argparse.ArgumentParser(description="BM25 search over the corpus.")
    parser.add_argument("query", nargs="?", help="question to search for")
    parser.add_argument("-k", type=int, default=config.TOP_K)
    parser.add_argument("--check", action="store_true", help="run all eval questions")
    args = parser.parse_args()

    index = BM25Index(load_corpus())
    if args.check:
        _check(index, args.k)
    elif args.query:
        print(f"query tokens: {tokenize(args.query)}")
        _print_hits(index.search(args.query, args.k))
    else:
        parser.print_help()


if __name__ == "__main__":
    _main()
