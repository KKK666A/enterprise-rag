"""Offline coverage for the public RRF result limit."""

import importlib
import sys
import types
import unittest
from pathlib import Path


BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))


def _load_hybrid_search():
    modules = {
        "jieba": types.SimpleNamespace(lcut=lambda text: text.split()),
        "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
        "pymilvus": types.SimpleNamespace(MilvusClient=object),
        "rank_bm25": types.SimpleNamespace(BM25Okapi=object),
        "embedding_model": types.SimpleNamespace(EmbedddingModel=object),
    }
    for name, module in modules.items():
        sys.modules.setdefault(name, module)
    return importlib.import_module("hybrid_search")


hybrid_search = _load_hybrid_search()


class RrfResultLimitTests(unittest.TestCase):
    def test_returns_only_the_three_highest_ranked_documents(self):
        vector_hits = [
            {
                "id": document_id,
                "score": 1.0 - rank / 10,
                "text": f"Synthetic policy section {document_id}",
                "source": "synthetic-policy.txt",
            }
            for rank, document_id in enumerate(range(101, 106), start=1)
        ]

        results = hybrid_search.rrf_fusion([], vector_hits)

        self.assertEqual([row["id"] for row in results], [101, 102, 103])
        self.assertTrue(all(row["vector_rank"] <= 3 for row in results))


if __name__ == "__main__":
    unittest.main()
