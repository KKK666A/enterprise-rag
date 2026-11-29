"""Regression coverage for fusion when neither retriever finds a match."""

import importlib
import sys
import types
import unittest
from pathlib import Path


BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

# hybrid_search imports service integrations at module load time.  Lightweight
# stubs keep this unit test offline and focused on the pure fusion helper.
sys.modules.setdefault("jieba", types.SimpleNamespace(lcut=lambda text: [text]))
sys.modules.setdefault("dotenv", types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None))
sys.modules.setdefault(
    "pymilvus", types.SimpleNamespace(MilvusClient=object)
)
sys.modules.setdefault(
    "rank_bm25", types.SimpleNamespace(BM25Okapi=object)
)
sys.modules.setdefault(
    "embedding_model", types.SimpleNamespace(EmbedddingModel=object)
)

hybrid_search = importlib.import_module("hybrid_search")


class EmptyRouteFusionTests(unittest.TestCase):
    def test_empty_retrieval_routes_return_no_sources(self):
        self.assertEqual(hybrid_search.rrf_fusion([], []), [])


if __name__ == "__main__":
    unittest.main()
