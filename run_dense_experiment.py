"""Stretch experiment: does semantic matching (dense / hybrid) beat BM25 here?

    pip install -r requirements-dense.txt      # once; the model (65 MB) downloads on first run
    python run_dense_experiment.py             # writes results/dense_report.md

Decision rule, fixed BEFORE running (JOURNAL entry 8): a variant replaces the BM25 baseline only if
it keeps 0 unsafe answers AND 8/8 official AND has fewer missed answers, with every answer citing
all the sections it needs.
"""
from __future__ import annotations

from assistant import config
from assistant.decide import ANSWER, Decider, subject
from assistant.dense import Embedder, HybridIndex, RerankIndex, RRFIndex, SemanticDecider
from assistant.evaluate import Row, by_set, evaluate, load_questions
from assistant.ingest import extract_entities, load_corpus
from assistant.retrieve import BM25Index
from run_eval import ids

REPORT_PATH = config.ROOT / "results" / "dense_report.md"
RETRIEVERS = (("BM25", 1.0), ("hybrid", config.HYBRID_ALPHA), ("dense", 0.0))
MATCH_SWEEP = (0.70, 0.75, 0.80, 0.85, 0.90)


def complete(row: Row) -> bool:
    """An answer cites every section it needs: catches half-answers that is_correct lets through."""
    want = row.q.get("expected_sections") or []
    return set(want) <= {h.chunk.citation for h in row.decision.evidence}


def outcome(rows: list[Row]) -> dict:
    stats = by_set(rows)
    answered = [r for r in rows if r.q["expected_behavior"] == "answer" and r.decision.status == ANSWER]
    return {"official": f"{stats['official']['correct']}/{stats['official']['n']}",
            "extended": f"{stats['extended']['correct']}/{stats['extended']['n']}",
            "unsafe": stats["all"]["unsafe"], "missed": stats["all"]["missed"],
            "complete": f"{sum(complete(r) for r in answered)}/{len(answered)}",
            "ok": {r.q["id"]: r.ok for r in rows}}


def ratio_median(index, questions: list[dict]) -> float | None:
    """How close the runner-up is to the top. The gates read these ratios (support 0.5, ambiguity 0.8),
    so a retriever that pushes them all towards 1 changes what the gates decide."""
    if isinstance(index, RerankIndex):
        return None  # reorders only: the order no longer follows the scores, so the ratio means nothing
    ratios = sorted(h[1].score / h[0].score for h in (index.search(q["question"], k=2) for q in questions)
                    if len(h) == 2 and h[0].score > 0)
    return ratios[len(ratios) // 2] if ratios else 0.0


def fmt_ratio(value: float | None) -> str:
    return "n/a (reorders only)" if value is None else f"{value:.2f}"


# --- A. retrieval alone ------------------------------------------------------------------------

def retrieval_table(indexes: dict, questions: list[dict]) -> list[str]:
    """Raw top-3, no gates and no entity filter: what each retriever finds on its own."""
    answerable = [q for q in questions if q["type"] == "answerable"]
    some_index = next(iter(indexes.values()))
    known = {e for c in some_index.chunks for e in extract_entities(c.index_text)}
    # Questions naming IDs the corpus knows (Q6's ID exists nowhere, so every chunk would "intrude").
    named = [q for q in questions if extract_entities(q["question"])
             and set(extract_entities(q["question"])) <= known]
    out = ["| Retriever | file@1 | sec@1 | sec@3 | all_secs@3 | other-equipment chunks in top 3 (questions naming a known ID) | median score #2 / #1 (all questions) |",
           "|---|---|---|---|---|---|---|"]
    for name, index in indexes.items():
        n = {"file@1": 0, "sec@1": 0, "sec@3": 0, "all": 0}
        for q in answerable:
            hits = index.search(q["question"], k=3)
            cites, files = [h.chunk.citation for h in hits], [h.chunk.source for h in hits]
            n["file@1"] += files[:1] != [] and files[0] in q["expected_sources"]
            n["sec@1"] += cites[:1] != [] and cites[0] in q["expected_sections"]
            n["sec@3"] += any(c in q["expected_sections"] for c in cites)
            n["all"] += all(s in cites for s in q["expected_sections"])
        intruded = [q["id"] for q in named for h in index.search(q["question"], k=3)
                    if not set(subject(h.chunk)) & set(extract_entities(q["question"]))]
        out.append(f"| {name} | {n['file@1']}/{len(answerable)} | {n['sec@1']}/{len(answerable)} | "
                   f"{n['sec@3']}/{len(answerable)} | {n['all']}/{len(answerable)} | "
                   f"{len(intruded)}/{3 * len(named)} ({', '.join(intruded) or '-'}) | {fmt_ratio(ratio_median(index, questions))} |")
    return out


# --- B/C. end to end ------------------------------------------------------------------------------

def grid(indexes: dict, embedder: Embedder, questions: list[dict]) -> tuple[list[str], dict, dict]:
    baseline = outcome(evaluate(Decider(indexes["BM25"]), questions))
    out = ["| Retrieval | Coverage | Official | Extended | Unsafe | Missed | Answers citing all needed sections | Changes vs BM25 + lexical |",
           "|---|---|---|---|---|---|---|---|"]
    all_rows = {}
    for name, index in indexes.items():
        for cov in ("lexical", "semantic"):
            decider = Decider(index) if cov == "lexical" else SemanticDecider(index, embedder)
            rows = evaluate(decider, questions)
            all_rows[(name, cov)] = rows
            o = outcome(rows)
            flips = [f"{q} {'✓' if ok else '✗'}" for q, ok in o["ok"].items() if ok != baseline["ok"][q]]
            out.append(f"| {name} | {cov} | {o['official']} | {o['extended']} | {ids(o['unsafe'])} | "
                       f"{ids(o['missed'])} | {o['complete']} | {', '.join(flips) or '-'} |")
    return out, all_rows, baseline


def match_sweep(indexes: dict, embedder: Embedder, questions: list[dict]) -> list[str]:
    out = ["| Retrieval | SEMANTIC_MATCH | Official | Extended | Unsafe | Missed | Complete answers |",
           "|---|---|---|---|---|---|---|"]
    for name in ("BM25", "hybrid"):
        for m in MATCH_SWEEP:
            o = outcome(evaluate(SemanticDecider(indexes[name], embedder, match=m), questions))
            mark = " (default)" if m == config.SEMANTIC_MATCH else ""
            out.append(f"| {name} | {m:.2f}{mark} | {o['official']} | {o['extended']} | "
                       f"{ids(o['unsafe'])} | {ids(o['missed'])} | {o['complete']} |")
    return out


# --- D. cosine as the abstain signal -------------------------------------------------------------

def cosine_signal(index: HybridIndex, questions: list[dict]) -> list[str]:
    """Same test as eval_report §3.3, with the query-to-best-evidence cosine as a third signal."""
    plain = BM25Index(index.chunks)  # raw BM25 scores (the hybrid index scales them to the top = 1)
    rows = [r for r in evaluate(Decider(plain, min_coverage=0.0), questions) if r.decision.status == ANSWER]
    def cos(r: Row) -> float:
        sims = index.cosines(r.q["question"])
        return max(float(sims[index.chunks.index(h.chunk)]) for h in r.decision.evidence)
    signals = {"top BM25 score": lambda r: r.decision.hits[0].score,
               "lexical coverage": lambda r: r.decision.coverage, "cosine": cos}
    out = ["| id | should answer | top BM25 score | lexical coverage | cosine |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=cos, reverse=True):
        yes = r.q["expected_behavior"] == "answer"
        out.append(f"| {r.q['id']} | {'yes' if yes else '**no**'} | " +
                   " | ".join(f"{f(r):.2f}" for f in signals.values()) + " |")
    should = [r for r in rows if r.q["expected_behavior"] == "answer"]
    block = [r for r in rows if r.q["expected_behavior"] != "answer"]
    out.append("")
    for name, f in signals.items():
        bar = max(f(r) for r in block)
        kept = [r.q["id"] for r in should if f(r) > bar]
        out.append(f"- **{name}**: zero unsafe answers needs > {bar:.2f}, keeping "
                   f"{len(kept)}/{len(should)} answerable ({', '.join(kept) or 'none'}).")
    return out


# --- E. traces of every change ---------------------------------------------------------------------

def change_traces(all_rows: dict, baseline: dict) -> list[str]:
    out = []
    for (name, cov), rows in all_rows.items():
        for r in rows:
            d = r.decision
            if r.ok == baseline["ok"][r.q["id"]] and "≈" not in d.reason:
                continue  # nothing changed and no near-synonym was used
            cited = sorted({h.chunk.citation for h in d.evidence}) if d.status == ANSWER else []
            out += ["```text", f"{r.q['id']} · {name} + {cov} coverage · expected {r.q['expected_behavior']} · "
                    f"got {d.status} · {'PASS' if r.ok else 'FAIL'}"
                    + ("" if d.status != ANSWER or complete(r) else " (INCOMPLETE: a needed section is not cited)"),
                    f"Q: {r.q['question']}", f"Reason: {d.reason}"]
            out += [f"Cites: {c}" for c in cited] + ["```", ""]
    return out


def main() -> None:
    questions = load_questions()
    chunks = load_corpus()
    embedder = Embedder()
    indexes = {name: HybridIndex(chunks, embedder, alpha) for name, alpha in RETRIEVERS}
    indexes["hybrid (RRF)"] = RRFIndex(chunks, embedder)
    indexes["BM25 → rerank"] = RerankIndex(indexes["BM25"])
    indexes["RRF → rerank"] = RerankIndex(indexes["hybrid (RRF)"])

    retrieval = retrieval_table(indexes, questions)
    table, all_rows, baseline = grid(indexes, embedder, questions)
    sweep = match_sweep(indexes, embedder, questions)
    signal = cosine_signal(indexes["BM25"], questions)
    traces = change_traces(all_rows, baseline)
    print("\n".join(retrieval + [""] + table + [""] + sweep + [""] + signal))

    report = [
        "# Dense / hybrid experiment", "",
        "Generated by `python run_dense_experiment.py`; do not edit by hand.", "",
        f"Model `{config.DENSE_MODEL}` · hybrid alpha={config.HYBRID_ALPHA} (not tuned) · RRF k={config.RRF_K} (paper default) · reranker `{config.RERANK_MODEL}` on the top {config.RERANK_CANDIDATES}, reorder only · "
        f"SEMANTIC_MATCH={config.SEMANTIC_MATCH} (calibrated on generic word pairs) · all other settings as in eval_report.md.", "",
        "Decision rule fixed before running: replace BM25 only if 0 unsafe AND 8/8 official AND fewer missed, "
        "with every answer citing all the sections it needs.", "",
        "## A. Retrieval alone (top 3, no gates, no entity filter)", "", *retrieval, "",
        "## B. End to end: retrieval × coverage", "",
        "Lexical coverage = the baseline gate. Semantic coverage also accepts a near-synonym found in the evidence.", "",
        *table, "",
        "## C. Sensitivity of SEMANTIC_MATCH", "", *sweep, "",
        "## D. Cosine as the abstain signal", "",
        "Questions where gate 5 alone decides (as in eval_report §3.3), with the embedding cosine added.", "",
        *signal, "",
        "## E. Traces: every question whose outcome changed, and every near-synonym accepted", "", *traces,
    ]
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8", newline="\n")
    print(f"\nReport written to {REPORT_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
