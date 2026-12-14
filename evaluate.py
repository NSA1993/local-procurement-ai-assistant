"""Evaluate lexical and TF-IDF retrieval with fixed labelled demonstration queries."""
import json
from pathlib import Path
from assistant import KnowledgeIndex, load_documents, ROOT


def evaluate(index, examples, method, k=3):
    if not examples:
        raise ValueError("Evaluation set is empty.")
    known_ids = {doc.id for doc in index.documents}
    rows = []
    for example in examples:
        relevant = set(example["relevant"])
        if not relevant or not relevant <= known_ids:
            raise ValueError("Each query requires valid relevant document IDs.")
        ids = [hit.document.id for hit in index.search(example["query"], k, method)]
        ranks = [i + 1 for i, doc_id in enumerate(ids) if doc_id in relevant]
        rows.append({
            "query": example["query"], "relevant": sorted(relevant),
            "retrieved": ids, "hit_at_1": int(1 in ranks),
            "recall_at_k": len(ranks) / len(relevant),
            "reciprocal_rank_at_k": 1 / min(ranks) if ranks else 0,
        })
    return {
        "number_of_queries": len(rows), "k": k,
        "hit_at_1": round(sum(r["hit_at_1"] for r in rows) / len(rows), 4),
        "mean_recall_at_k": round(sum(r["recall_at_k"] for r in rows) / len(rows), 4),
        "mrr_at_k": round(sum(r["reciprocal_rank_at_k"] for r in rows) / len(rows), 4),
        "per_query": rows,
    }


if __name__ == "__main__":
    examples = json.loads((ROOT / "data" / "evaluation.json").read_text())
    index = KnowledgeIndex(load_documents())
    results = {method: evaluate(index, examples, method)
               for method in ("keyword", "tfidf")}
    out = ROOT / "outputs" / "evaluation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for method, metrics in results.items():
        print(method, {k: v for k, v in metrics.items() if k != "per_query"})
