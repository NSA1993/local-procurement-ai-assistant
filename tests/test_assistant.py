import json
import unittest
from assistant import KnowledgeIndex, load_documents, ROOT
from evaluate import evaluate


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_documents()
        cls.index = KnowledgeIndex(cls.documents)

    def test_unique_document_ids(self):
        self.assertEqual(len(self.documents), len({d.id for d in self.documents}))

    def test_relevant_source(self):
        hits = self.index.search("What belongs in a three-way match?")
        self.assertEqual(hits[0].document.id, "DEMO-10")

    def test_vendor_alias(self):
        self.assertEqual(self.index.search("vendor qualification")[0].document.id, "DEMO-02")

    def test_no_match(self):
        self.assertEqual(self.index.search("volcanoes penguins astronomy"), [])
        self.assertEqual(self.index.response("the and what")["sources"], [])

    def test_source_passage_is_verbatim(self):
        result = self.index.response("cycle counting", 2)
        by_id = {doc.id: doc for doc in self.documents}
        for source in result["sources"]:
            self.assertEqual(source["passage"], by_id[source["id"]].body)

    def test_stable_order(self):
        self.assertEqual(self.index.search("supplier delivery"),
                         self.index.search("supplier delivery"))

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            self.index.search("stock", 0)

    def test_metrics_within_bounds(self):
        examples = json.loads((ROOT / "data" / "evaluation.json").read_text())
        for method in ("tfidf", "keyword"):
            result = evaluate(self.index, examples, method)
            for metric in ("hit_at_1", "mean_recall_at_k", "mrr_at_k"):
                self.assertGreaterEqual(result[metric], 0)
                self.assertLessEqual(result[metric], 1)

    def test_known_metric(self):
        outcome = evaluate(self.index, [{"query": "volcanoes penguins", "relevant": ["DEMO-01"]}], "tfidf")
        self.assertEqual(outcome["mrr_at_k"], 0)
        self.assertEqual(outcome["mean_recall_at_k"], 0)


if __name__ == "__main__":
    unittest.main()
