"""Regression coverage for provider response ordering."""

import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]


class _EmbeddingResponse:
    status_code = 200
    output = {
        "embeddings": [
            {"index": 1, "embedding": [2.0, 2.0]},
            {"index": 0, "embedding": [1.0, 1.0]},
        ]
    }


class EmbeddingResponseOrderTests(unittest.TestCase):
    def test_encode_restores_input_order_from_response_indices(self):
        dashscope = types.ModuleType("dashscope")
        dashscope.base_http_api_url = ""
        dashscope.MultiModalEmbedding = types.SimpleNamespace(
            call=lambda **_kwargs: _EmbeddingResponse()
        )
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = lambda *_args, **_kwargs: None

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
            clear=True,
        ):
            spec = importlib.util.spec_from_file_location(
                "embedding_model_under_test",
                BACKEND_DIR / "embedding_model.py",
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            model = module.EmbedddingModel()
            vectors = model.encode(["first synthetic text", "second synthetic text"])

        self.assertEqual(vectors, [[1.0, 1.0], [2.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
