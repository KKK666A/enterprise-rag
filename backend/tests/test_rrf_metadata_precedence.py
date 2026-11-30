import importlib.util
import sys
import types
import unittest
from pathlib import Path


def load_hybrid_search():
    """Load the fusion helper without installing its service dependencies."""
    stubs = {
        "jieba": types.SimpleNamespace(lcut=lambda text: text.split()),
        "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
        "pymilvus": types.SimpleNamespace(MilvusClient=object),
        "rank_bm25": types.SimpleNamespace(BM25Okapi=object),
        "embedding_model": types.SimpleNamespace(EmbedddingModel=object),
    }
    for name, module in stubs.items():
        sys.modules.setdefault(name, module)

    module_path = Path(__file__).parents[1] / "hybrid_search.py"
    spec = importlib.util.spec_from_file_location("hybrid_search_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RrfMetadataPrecedenceTests(unittest.TestCase):
    def test_first_route_supplies_display_metadata_for_shared_document(self):
        hybrid_search = load_hybrid_search()
        keyword_hits = [
            {
                "id": 17,
                "score": 2.5,
                "text": "Synthetic policy excerpt",
                "source": "synthetic-policy.txt",
            }
        ]
        vector_hits = [
            {
                "id": 17,
                "score": 0.88,
                "text": "Stale replica text",
                "source": "stale-replica.txt",
            }
        ]

        result = hybrid_search.rrf_fusion(keyword_hits, vector_hits)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "Synthetic policy excerpt")
        self.assertEqual(result[0]["source"], "synthetic-policy.txt")
        self.assertEqual(result[0]["bm25_rank"], 1)
        self.assertEqual(result[0]["vector_rank"], 1)
        self.assertEqual(result[0]["bm25_score"], 2.5)
        self.assertEqual(result[0]["vector_score"], 0.88)


if __name__ == "__main__":
    unittest.main()
