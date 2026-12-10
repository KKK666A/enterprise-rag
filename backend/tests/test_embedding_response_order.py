"""Regression coverage for provider responses returned out of input order."""

import importlib.util
import os
import sys
import types
import unittest
from http import HTTPStatus
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]


class _Response:
    status_code = HTTPStatus.OK
    output = {
        "embeddings": [
            {"index": 1, "embedding": [0.3, 0.4]},
            {"index": 0, "embedding": [0.1, 0.2]},
        ]
    }


class EmbeddingResponseOrderTests(unittest.TestCase):
    def test_encode_restores_input_order_from_provider_indices(self):
        dashscope = types.ModuleType("dashscope")
        dashscope.base_http_api_url = None
        dashscope.MultiModalEmbedding = types.SimpleNamespace(
            call=lambda **_kwargs: _Response()
        )
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = lambda *_args, **_kwargs: None

        module_path = BACKEND_DIR / "embedding_model.py"
        spec = importlib.util.spec_from_file_location(
            "embedding_model_response_order_test", module_path
        )
        module = importlib.util.module_from_spec(spec)

        environment = {
            "EMBEDDING_API_KEY": "synthetic-key",
            "EMBEDDING_MODEL": "synthetic-model",
            "EMBEDDING_DIMENSIONS": "2",
        }
        with patch.dict(sys.modules, {"dashscope": dashscope, "dotenv": dotenv}), patch.dict(
            os.environ, environment, clear=True
        ):
            spec.loader.exec_module(module)
            model = module.EmbedddingModel()
            vectors = model.encode(["first text", "second text"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])


if __name__ == "__main__":
    unittest.main()
