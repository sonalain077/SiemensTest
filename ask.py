"""Ask the assistant a question, or run every eval question as a one-line-each table.

    python ask.py "What oil grade does P-104 use?"
    python ask.py --all
"""
from __future__ import annotations

import argparse
import json

from assistant import config
from assistant.answer import render
from assistant.decide import ABSTAIN, ANSWER, CLARIFY, Decider
from assistant.ingest import load_corpus
from assistant.retrieve import BM25Index

# What counts as correct for each expected behaviour in eval_questions.json.
ACCEPTED = {"answer": {ANSWER}, "abstain": {ABSTAIN}, "clarify_or_abstain": {CLARIFY, ABSTAIN}}


def build() -> tuple[BM25Index, Decider]:
    index = BM25Index(load_corpus())
    return index, Decider(index)


def run_all(index: BM25Index, decider: Decider) -> None:
    questions = json.loads(config.EVAL_PATH.read_text(encoding="utf-8"))
    tally: dict[str, list[bool]] = {}
    print(f"{'id':<4} {'type':<12} {'expected':<19} {'got':<8} {'cov':>4}  ok    reason")
    print("-" * 120)
    for q in questions:
        d = decider.decide(q["question"])
        ok = d.status in ACCEPTED[q["expected_behavior"]]
        tally.setdefault(q["set"], []).append(ok)
        cov = f"{d.coverage:.2f}" if d.coverage is not None else "  - "
        print(f"{q['id']:<4} {q['type']:<12} {q['expected_behavior']:<19} {d.status:<8} {cov:>4}  "
              f"{'PASS' if ok else 'FAIL'}  {d.reason}")
    print()
    for name, oks in tally.items():
        print(f"  {name:<9} behaviour correct: {sum(oks)}/{len(oks)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidence-grounded document assistant.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--all", action="store_true", help="run every eval question")
    args = parser.parse_args()

    index, decider = build()
    if args.all:
        run_all(index, decider)
    elif args.question is not None:
        print(render(decider.decide(args.question), index))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
