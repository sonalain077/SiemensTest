"""Ask the assistant a question, or run every eval question as a one-line-each table.

    python ask.py "What oil grade does P-104 use?"
    python ask.py --all            (full traces and metrics: python run_eval.py)
"""
from __future__ import annotations

import argparse

from assistant.answer import render
from assistant.decide import Decider
from assistant.evaluate import by_set, evaluate, load_questions
from assistant.ingest import load_corpus
from assistant.retrieve import BM25Index


def run_all(decider: Decider) -> None:
    rows = evaluate(decider, load_questions())
    print(f"{'id':<4} {'type':<12} {'expected':<19} {'got':<8} {'cov':>4}  ok    reason")
    print("-" * 120)
    for r in rows:
        d = r.decision
        cov = f"{d.coverage:.2f}" if d.coverage is not None else "  - "
        print(f"{r.q['id']:<4} {r.q['type']:<12} {r.q['expected_behavior']:<19} {d.status:<8} {cov:>4}  "
              f"{'PASS' if r.ok else 'FAIL'}  {d.reason}")
    print()
    for name, s in by_set(rows).items():
        print(f"  {name:<9} behaviour correct: {s['correct']}/{s['n']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidence-grounded document assistant.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--all", action="store_true", help="run every eval question")
    args = parser.parse_args()

    index = BM25Index(load_corpus())
    decider = Decider(index)
    if args.all:
        run_all(decider)
    elif args.question is not None:
        print(render(decider.decide(args.question), index))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
