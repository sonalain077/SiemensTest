# Evidence-Grounded Document Assistant

A small local assistant that answers questions about short operational documents (pumps, a compressor, incident reports).
For each question it either answers with a citation, asks which equipment you mean, or says it can't answer from the documents.
Every decision comes with a one-line reason.

No LLM, no paid API, no framework. It runs offline in plain Python and the same question always gets the same output.

**The full walkthrough is in [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)**: approach, results, misses and
experiments. `notebooks/walkthrough.html` is the same without the code.

## Run it

Python 3.10 or newer, nothing to install.

```
python ask.py "What oil does P-104 use?"      # one question
python ask.py --all                           # all eval questions, one line each
python run_eval.py                            # full traces and metrics, written to results/eval_report.md
```

```text
$ python ask.py "What is the pump's alarm threshold?"
CLARIFY: The question fits 2 different pieces of equipment about equally well.
  Which one do you mean?
  - P-105: Booster Pump P-105 — Operating & Maintenance Notes  [pump_p105_maintenance.md § Normal Operating Envelope]
  - P-104: Centrifugal Feed Pump P-104 — Operating & Maintenance Notes  [pump_p104_maintenance.md § Normal Operating Envelope]
```

## How it works

```
question -> tokenize -> BM25 over section chunks -> decision rules -> answer / clarify / abstain
```

- **Chunks**: one per markdown section, with the document title indexed alongside.
- **Retrieval**: BM25, with equipment IDs like `P-104` kept as one token.
- **Decision**: ordered rules in `assistant/decide.py`. It declines when less than half of the question's content
  (weighted by word rarity) is found in the evidence, and asks when the question fits two pieces of equipment equally well.

## Results

| Questions | Correct | Unsafe answers | Missed answers |
|---|---|---|---|
| Provided Q1–Q8 | 8/8 | 0 | 0 |
| Added Q9–Q14 | 4/6 | 0 | 2 (Q9, Q12) |

An unsafe answer is one given when it should have declined or asked. Hit@1 and Hit@3 are both 6/6 on the answerable questions.
Both misses are synonym problems ("changed" vs "Replace", "fix" vs "Corrective Actions"), and both fail safe: the assistant declines.

The original dataset is untouched in `Evidence_Grounded_Assistant_Dataset/`. In `data/` I added a second pump (P-105) and
six questions that each target one weakness.

## Repository

```
assistant/              config (thresholds and why), ingest, retrieve, decide, answer, evaluate
assistant/dense.py      embeddings, RRF, reranker (optional experiments only)
ask.py, run_eval.py     one question / full evaluation
run_dense_experiment.py semantic-search experiments: pip install -r requirements.txt
data/                   documents and eval_questions.json
notebooks/              walkthrough
results/                generated reports
```
