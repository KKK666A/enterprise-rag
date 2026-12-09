"""Regression test for Milvus query iterator cleanup on read failures."""

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock


BACKEND_DIR = Path(__file__).resolve().parents[1]


class ReadDocumentsFailureCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(BACKEND_DIR))

        cls._saved_modules = {
            name: sys.modules.get(name)
            for name in ("dotenv", "jieba", "pymilvus", "rank_bm25", "embedding_model")
        }

        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = Mock()
        jieba = types.ModuleType("jieba")
        jieba.lcut = Mock(return_value=[])
        pymilvus = types.ModuleType("pymilvus")
        pymilvus.MilvusClient = object
        rank_bm25 = types.ModuleType("rank_bm25")
        rank_bm25.BM25Okapi = object
        embedding_model = types.ModuleType("embedding_model")
        embedding_model.EmbedddingModel = object

        sys.modules.update(
            {
                "dotenv": dotenv,
                "jieba": jieba,
                "pymilvus": pymilvus,
                "rank_bm25": rank_bm25,
                "embedding_model": embedding_model,
            }
        )
        sys.modules.pop("hybrid_search", None)
        cls.hybrid_search = importlib.import_module("hybrid_search")

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("hybrid_search", None)
        for name, module in cls._saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        sys.path.remove(str(BACKEND_DIR))

    def test_closes_iterator_when_next_batch_raises(self):
        iterator = Mock()
        iterator.next.side_effect = RuntimeError("synthetic read failure")
        client = Mock()
        client.query_iterator.return_value = iterator

        with self.assertRaisesRegex(RuntimeError, "synthetic read failure"):
            self.hybrid_search.read_documents(client)

        iterator.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
