"""Full evaluation: per-question traces, metrics, two experiments, and results/eval_report.md.

    python run_eval.py            # traces + summary in the console, report written to results/
    python run_eval.py --quiet    # summary only

The report has no timestamp on purpose: the same code gives the same file, so git diffs of
the report show only real behaviour changes.
"""
from __future__ import annotations

import argparse

from assistant import config
from assistant.answer import render
from assistant.decide import ANSWER, Decider
from assistant.evaluate import Row, by_set, evaluate, load_questions
from assistant.ingest import load_corpus
from assistant.retrieve import BM25Index

REPORT_PATH = config.ROOT / "results" / "eval_report.md"
SWEEP = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70)


def frac(pair: tuple[int, int]) -> str:
    return f"{pair[0]}/{pair[1]}"


def ids(question_ids: list[str]) -> str:
    return f"{len(question_ids)} ({', '.join(question_ids)})" if question_ids else "0"


# --- traces ----------------------------------------------------------------------------------

def trace(row: Row, index: BM25Index) -> str:
    q, d = row.q, row.decision
    lines = [
        f"{q['id']} [{q['set']} · {q['type']}]  {'PASS' if row.ok else 'FAIL'}",
        f"Question : {q['question']}",
        f"Expected : {q['expected_behavior']}  sources={q.get('expected_sections') or q['expected_sources'] or '-'}",
        f"Got      : {d.status}  coverage={'-' if d.coverage is None else f'{d.coverage:.2f}'}"
        + (f"  missing={list(d.missing)}" if d.missing else ""),
        "Top chunks (after entity filter):",
    ]
    lines += [f"  {i}. {h.score:5.2f}  {h.chunk.citation}  matched={list(h.matched)}"
              for i, h in enumerate(d.hits, 1)] or ["  (none)"]
    lines += ["Output:"] + ["  " + l for l in render(d, index).splitlines()]
    return "\n".join(lines)


# --- tables ----------------------------------------------------------------------------------

def summary_tables(stats: dict) -> list[str]:
    out = ["| Set | Behaviour correct | Answerable | Unanswerable | Ambiguous | Unsafe answers | Missed answers |",
           "|---|---|---|---|---|---|---|"]
    for name, s in stats.items():
        t = s["by_type"]
        out.append(f"| {name} | **{s['correct']}/{s['n']}** | {frac(t['answerable'])} | "
                   f"{frac(t['unanswerable'])} | {frac(t['ambiguous'])} | "
                   f"{ids(s['unsafe'])} | {ids(s['missed'])} |")
    out += ["", "Retrieval on answerable questions (candidates after the entity filter):", "",
            "| Set | " + " | ".join(stats["all"]["retrieval"]) + " |",
            "|---|" + "---|" * len(stats["all"]["retrieval"])]
    for name, s in stats.items():
        out.append(f"| {name} | " + " | ".join(frac(v) for v in s["retrieval"].values()) + " |")
    a = stats["all"]
    out += ["", f"Abstention (counting clarify as not answering), all questions: "
                f"precision {frac(a['abstain_precision'])}, recall {frac(a['abstain_recall'])}."]
    return out


def per_question_table(rows: list[Row]) -> list[str]:
    out = ["| id | set | type | expected | got | coverage | result | reason |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r.decision
        cov = "-" if d.coverage is None else f"{d.coverage:.2f}"
        out.append(f"| {r.q['id']} | {r.q['set']} | {r.q['type']} | {r.q['expected_behavior']} | "
                   f"{d.status} | {cov} | {'PASS' if r.ok else '**FAIL**'} | {d.reason} |")
    return out


# --- experiments ---------------------------------------------------------------------------

def chunking_experiment(questions: list[dict]) -> list[str]:
    out = ["| Chunk mode | Chunks | Hit@1 (file) | sec@1 | Official | Extended | Unsafe answers |",
           "|---|---|---|---|---|---|---|"]
    for mode in ("section", "doc", "bullet"):
        index = BM25Index(load_corpus(mode=mode))
        stats = by_set(evaluate(Decider(index), questions))
        a = stats["all"]
        sec1 = "n/a (one chunk per file)" if mode == "doc" else frac(a["retrieval"]["sec@1"])
        out.append(f"| {mode}{' (default)' if mode == config.CHUNK_MODE else ''} | {len(index.chunks)} | "
                   f"{frac(a['retrieval']['file@1'])} | {sec1} | "
                   f"{stats['official']['correct']}/{stats['official']['n']} | "
                   f"{stats['extended']['correct']}/{stats['extended']['n']} | {ids(a['unsafe'])} |")
    return out


def threshold_sweep(index: BM25Index, questions: list[dict], baseline: list[Row]) -> list[str]:
    base_ok = {r.q["id"]: r.ok for r in baseline}
    out = ["| MIN_COVERAGE | Official | Extended | Unsafe answers | Missed answers | Changes vs 0.50 |",
           "|---|---|---|---|---|---|"]
    for t in SWEEP:
        rows = evaluate(Decider(index, min_coverage=t), questions)
        stats = by_set(rows)
        flips = [f"{r.q['id']} {'✓' if r.ok else '✗'}" for r in rows if r.ok != base_ok[r.q["id"]]]
        mark = " (default)" if t == config.MIN_COVERAGE else ""
        out.append(f"| {t:.2f}{mark} | {stats['official']['correct']}/{stats['official']['n']} | "
                   f"{stats['extended']['correct']}/{stats['extended']['n']} | "
                   f"{ids(stats['all']['unsafe'])} | "
                   f"{ids(stats['all']['missed'])} | {', '.join(flips) or '-'} |")
    return out


def signal_comparison(index: BM25Index, questions: list[dict]) -> list[str]:
    """Why gate 5 uses coverage rather than a minimum BM25 score (the plan's first idea).

    With the coverage gate switched off (min_coverage=0), the questions that end in an answer are
    exactly those where gate 5 alone decides. For each signal, the strictest setting that answers
    none of the should-not-answer questions is the highest value any of them reaches; we then count
    how many answerable questions are still above it.
    """
    rows = [r for r in evaluate(Decider(index, min_coverage=0.0), questions)
            if r.decision.status == ANSWER]
    should = [r for r in rows if r.q["expected_behavior"] == "answer"]
    block = [r for r in rows if r.q["expected_behavior"] != "answer"]
    signals = {"top BM25 score": lambda r: r.decision.hits[0].score,
               "coverage": lambda r: r.decision.coverage}

    out = ["| id | should answer | top BM25 score | coverage |", "|---|---|---|---|"]
    for r in sorted(rows, key=signals["top BM25 score"], reverse=True):
        answerable = r.q["expected_behavior"] == "answer"
        out.append(f"| {r.q['id']} | {'yes' if answerable else '**no**'} | "
                   f"{r.decision.hits[0].score:.2f} | {r.decision.coverage:.2f} |")
    out.append("")
    for name, value in signals.items():
        bar = max((value(r) for r in block), default=0.0)
        kept = [r.q["id"] for r in should if value(r) > bar]
        out.append(f"- **{name}**: to answer none of {', '.join(r.q['id'] for r in block)} it must exceed "
                   f"{bar:.2f}, which still answers {len(kept)}/{len(should)} answerable questions "
                   f"({', '.join(kept) or 'none'}).")
    return out


# --- main ------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation and write the report.")
    parser.add_argument("--quiet", action="store_true", help="summary only, no per-question traces")
    args = parser.parse_args()

    questions = load_questions()
    index = BM25Index(load_corpus())
    rows = evaluate(Decider(index), questions)
    stats = by_set(rows)
    traces = [trace(r, index) for r in rows]

    if not args.quiet:
        for t in traces:
            print(t, end="\n\n")
    summary = summary_tables(stats)
    chunking = chunking_experiment(questions)
    sweep = threshold_sweep(index, questions, rows)
    signals = signal_comparison(index, questions)
    print("\n".join(summary + [""] + chunking + [""] + sweep + [""] + signals))

    settings = (f"chunk_mode=`{config.CHUNK_MODE}` · BM25 k1={config.BM25_K1}, b={config.BM25_B} · "
                f"top_k={config.TOP_K} · stemming={config.USE_STEMMING} · min_coverage={config.MIN_COVERAGE} · "
                f"support_ratio={config.SUPPORT_RATIO} · ambiguity_ratio={config.AMBIGUITY_RATIO}")
    report = [
        "# Evaluation report", "",
        "Generated by `python run_eval.py`; do not edit by hand.", "",
        f"Settings: {settings}", "",
        f"Corpus: {len(index.chunks)} chunks from {len({c.source for c in index.chunks})} documents. "
        f"Questions: {len(questions)} (Q1–Q8 official, as provided; Q9+ extended, added to target specific failure modes).", "",
        "## 1. Summary", "", *summary, "",
        "## 2. Per-question results", "", *per_question_table(rows), "",
        "## 3. Experiments", "",
        "### 3.1 Chunk granularity (everything else unchanged)", "", *chunking, "",
        "### 3.2 Sensitivity of the coverage threshold", "",
        "✓ / ✗ = the question passes / fails at this threshold but not at 0.50.", "", *sweep, "",
        "### 3.3 Abstain signal: coverage vs a minimum BM25 score", "",
        "Questions where the coverage gate alone decides (they would be answered with it switched off). "
        "A score threshold strict enough to cause no unsafe answers would decline almost everything.", "",
        *signals, "",
        "## 4. Per-question traces", "",
    ]
    for t in traces:
        report += ["```text", t, "```", ""]

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8", newline="\n")  # same bytes on every OS
    print(f"\nReport written to {REPORT_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
