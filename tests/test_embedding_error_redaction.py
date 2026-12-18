"""Regression test for safe embedding-provider error reporting."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"


def load_embedding_module(fake_dashscope: ModuleType):
    fake_dotenv = ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None

    spec = importlib.util.spec_from_file_location(
        "embedding_model_under_test",
        BACKEND_DIR / "embedding_model.py",
    )
    module = importlib.util.module_from_spec(spec)

    with patch.dict(
        sys.modules,
        {"dashscope": fake_dashscope, "dotenv": fake_dotenv},
    ):
        spec.loader.exec_module(module)

    return module


class EmbeddingErrorRedactionTest(unittest.TestCase):
    def test_provider_message_is_not_exposed(self):
        response = SimpleNamespace(
            status_code=401,
            code="InvalidApiKey",
            request_id="synthetic-request-id",
            message="authorization failed for secret-example-key",
        )
        fake_dashscope = ModuleType("dashscope")
        fake_dashscope.MultiModalEmbedding = SimpleNamespace(
            call=lambda **kwargs: response
        )
        module = load_embedding_module(fake_dashscope)
        model = module.EmbedddingModel.__new__(module.EmbedddingModel)
        model.api_key = "secret-example-key"
        model.model = "synthetic-model"
        model.dimension = 3

        with self.assertRaises(RuntimeError) as raised:
            model.encode(["synthetic document"])

        error = str(raised.exception)
        self.assertIn("status=401", error)
        self.assertIn("code=InvalidApiKey", error)
        self.assertIn("request_id=synthetic-request-id", error)
        self.assertNotIn(response.message, error)
        self.assertNotIn(model.api_key, error)


if __name__ == "__main__":
    unittest.main()
