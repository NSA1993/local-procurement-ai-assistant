"""Offline, extractive knowledge retrieval over fictitious procurement documents."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
STOP_WORDS = frozenset(
    "a an the is are was were be been being it its of for in to by with on and or as at "
    "from that this these those how what which when who where do does did should can may "
    "we our you your have has had any each whether before after".split()
)
ALIASES = {"vendor": "supplier", "vendors": "supplier", "suppliers": "supplier",
           "materials": "material", "goods": "goods", "picker": "picking",
           "buying": "purchasing", "purchase": "purchase", "damaged": "damage",
           "damages": "damage", "counts": "count", "counting": "count",
           "forecasts": "forecast", "documents": "document", "shipments": "shipment",
           "orders": "order", "requisitions": "requisition"}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    body: str


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float


def tokens(text: str) -> list[str]:
    return [ALIASES.get(word, word) for word in re.findall(r"[a-z0-9]+", text.lower())
            if word not in STOP_WORDS]


def features(text: str) -> Counter[str]:
    words = tokens(text)
    return Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])


def load_documents(path: Path = ROOT / "data" / "documents.json") -> list[Document]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents = [Document(**row) for row in raw]
    if not documents or len({d.id for d in documents}) != len(documents):
        raise ValueError("Documents must be nonempty and have unique IDs.")
    if any(not (d.id.strip() and d.title.strip() and d.body.strip()) for d in documents):
        raise ValueError("All document fields are required.")
    return documents


class KnowledgeIndex:
    def __init__(self, documents: list[Document]):
        if not documents:
            raise ValueError("At least one document is required.")
        self.documents = tuple(documents)
        self.counts = [features(d.title + " " + d.body) for d in documents]
        df = Counter(term for counts in self.counts for term in counts)
        self.idf = {term: math.log((1 + len(documents)) / (1 + n)) + 1
                    for term, n in df.items()}
        self.vectors = [self._vector(counts) for counts in self.counts]

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        weights = {term: (1 + math.log(count)) * self.idf[term]
                   for term, count in counts.items() if term in self.idf}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        return {term: w / norm for term, w in weights.items()} if norm else {}

    def search(self, query: str, top_k: int = 3, method: str = "tfidf") -> list[Hit]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if method not in {"tfidf", "keyword"}:
            raise ValueError("Unknown retrieval method.")
        words = set(tokens(query))
        query_vector = self._vector(features(query))
        hits = []
        for doc, vector in zip(self.documents, self.vectors):
            if method == "keyword":
                score = float(len(words & set(tokens(doc.title + " " + doc.body))))
            else:
                score = sum(weight * vector.get(term, 0.0)
                            for term, weight in query_vector.items())
            if score > 0:
                hits.append(Hit(doc, score))
        return sorted(hits, key=lambda h: (-h.score, h.document.id))[:top_k]

    def response(self, query: str, top_k: int = 3) -> dict:
        hits = self.search(query, top_k)
        return {
            "query": query,
            "mode": "extractive retrieval; no generated policy answer",
            "message": ("Review matching fictional source passages; relevance is not guaranteed."
                        if hits else "No matching terms found in the demonstration collection."),
            "sources": [{"id": h.document.id, "title": h.document.title,
                         "passage": h.document.body, "score": round(h.score, 4)}
                        for h in hits],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Natural-language question")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    index = KnowledgeIndex(load_documents())
    print(json.dumps(index.response(args.query, args.top_k), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
