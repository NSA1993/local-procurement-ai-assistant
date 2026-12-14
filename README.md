# Local Procurement AI Assistant

A research-oriented, AI-assisted educational prototype that retrieves relevant
passages from a small collection of **fictional procurement and inventory
documents**. It explores local, evidence-grounded decision support without a
cloud model, external API, or internet connection at runtime.

## Research question

Can a lightweight local retrieval model identify relevant policy passages for
natural-language supply chain questions, and how does its performance compare
with a simple keyword baseline?

## What it does

- Indexes 14 fictional documents on topics such as purchase requests, supplier
  qualification, inventory control, demand forecasting and invoice matching.
- Compares unique keyword overlap with TF-IDF cosine similarity over unigrams
  and adjacent token pairs. Both methods share the same small, explicit
  normalisation dictionary.
- Returns up to three ranked, verbatim source passages with document identifiers.
- Provides a command-line interface and a browser interface on the local loopback
  address. Empty or unrelated queries return no source when no terms match.
- Evaluates the two retrieval methods against the same 20 manually labelled
  demonstration questions, using the following metrics.

## Demonstration results

| Method | Hit@1 | Mean Recall@3 | MRR@3 |
| --- | ---: | ---: | ---: |
| Keyword overlap | 95.0% | 100.0% | 0.975 |
| TF-IDF cosine similarity | 95.0% | 100.0% | 0.975 |

Hit@1 is the fraction of questions with a relevant first result. Recall@3 is
the fraction of relevant documents retrieved in the first three results,
averaged across questions. MRR@3 averages the reciprocal rank of the first
relevant result (zero if none appears).

Both methods tie on this small, deliberately simple evaluation. The corpus,
normalisation rules and questions were designed together, so the results
are illustrative rather than independent evidence of generalisation.
The full per-query rankings are available in
[`outputs/evaluation.json`](outputs/evaluation.json).

## Run locally

Requires Python 3.10+; no third-party packages.

```bash
python assistant.py "Which records are needed for a three-way match?"
python evaluate.py
python -m unittest discover -s tests -v
```

For an optional browser demo:

```bash
python server.py
```

Open http://127.0.0.1:8765 in your browser. Stop the server with Ctrl+C.
The application uses the loopback address only and does not call external APIs.

Example: the question about a three-way match returns the fictional source
DEMO-10 (Invoice reconciliation), including its unmodified text about comparing
a supplier invoice, an authorised purchase order and a goods receipt.

## Project structure

```text
assistant.py                 # Indexing, ranked retrieval, CLI
server.py                    # Loopback-only HTTP demonstration
ui.html                      # Local browser interface
evaluate.py                  # Fixed-query retrieval evaluation
data/documents.json          # Fictional source collection
data/evaluation.json         # Labelled demonstration questions
outputs/evaluation.json      # Reproducible per-query results
tests/test_assistant.py      # Retrieval and metric checks
tests/test_server.py         # HTTP interface checks
```

## Scope, limitations and future research

This is an **extractive literature-style retrieval demonstration**, not a
generative LLM, implemented RAG pipeline, or a trained language model. It returns
evidence passages rather than creating an authoritative answer. It does not
establish real-world policy or make procurement decisions. TF-IDF measures
textual similarity, not confidence or verification.

Future work could compare BM25 and local semantic embeddings on independent
datasets, evaluate harder paraphrases and multi-document questions, and
experiment with an optional local LLM that answers only from cited evidence.
Independent validation should measure retrieval quality, answer faithfulness,
latency, failure cases and out-of-domain query handling.

Local processing does not by itself prevent cyber incidents. A production
deployment would require an approved threat model, access controls, secure
configuration, network review, encryption where appropriate, logging controls,
and independent security testing. This prototype is not security-certified,
does not implement authentication and must not be exposed to external traffic
or used with confidential documents.

## Data and attribution

All documents and test questions are invented for education. No company,
supplier, customer, government or operational records are included. This
portfolio prototype was prepared with AI-assisted coding for learning, review
and further development. Independently review and understand the code and
evaluation before presenting them as evidence of technical competence.
