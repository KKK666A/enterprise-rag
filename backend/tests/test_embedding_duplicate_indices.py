import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]


class EmbeddingDuplicateIndexTests(unittest.TestCase):
    def test_encode_rejects_duplicate_provider_indices(self):
        response = types.SimpleNamespace(
            status_code=200,
            output={
                "embeddings": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 0, "embedding": [0.3, 0.4]},
                ]
            },
        )
        dashscope = types.ModuleType("dashscope")
        dashscope.MultiModalEmbedding = types.SimpleNamespace(
            call=lambda **kwargs: response
        )
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = lambda *args, **kwargs: None

        with patch.dict(
            sys.modules,
            {"dashscope": dashscope, "dotenv": dotenv},
        ), patch.dict(
            os.environ,
            {
                "EMBEDDING_API_KEY": "synthetic-test-key",
                "EMBEDDING_MODEL": "synthetic-test-model",
                "EMBEDDING_DIMENSIONS": "2",
            },
            clear=False,
        ), patch.object(sys, "path", [str(BACKEND_DIR), *sys.path]):
            sys.modules.pop("embedding_model", None)
            module = importlib.import_module("embedding_model")
            model = module.EmbedddingModel()

            with self.assertRaisesRegex(RuntimeError, "索引"):
                model.encode(["synthetic first", "synthetic second"])


if __name__ == "__main__":
    unittest.main()
